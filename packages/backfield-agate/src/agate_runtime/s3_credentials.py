"""Flow S3 clients: static keys, AssumeRole, or the AWS credential chain when opted in."""

from __future__ import annotations

import os
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from datetime import datetime
from typing import Any

import boto3
from botocore.credentials import RefreshableCredentials
from botocore.exceptions import BotoCoreError
from botocore.session import get_session

# Not AWS_ROLE_ARN: that name selects the SDK web-identity credential provider.
S3_ROLE_ARN_ENV = "BACKFIELD_S3_ROLE_ARN"
# Operator opt-in (process environment): with no saved or set keys, use the AWS credential chain.
S3_USE_CREDENTIAL_CHAIN_ENV = "BACKFIELD_S3_USE_CREDENTIAL_CHAIN"
ROLE_SESSION_NAME = "backfield-s3"

_TRUTHY = frozenset({"1", "true", "yes"})

# Settings the AWS credential chain reads to find an identity. Project and organization secrets
# reach os.environ through env_overlay; they must not choose the process identity for the chain.
_CHAIN_STEERING_ENV = frozenset(
    {
        "AWS_PROFILE",
        "AWS_DEFAULT_PROFILE",
        "AWS_CONFIG_FILE",
        "AWS_SHARED_CREDENTIALS_FILE",
        "AWS_CONTAINER_CREDENTIALS_RELATIVE_URI",
        "AWS_CONTAINER_CREDENTIALS_FULL_URI",
        "AWS_CONTAINER_AUTHORIZATION_TOKEN",
        "AWS_CONTAINER_AUTHORIZATION_TOKEN_FILE",
        "AWS_WEB_IDENTITY_TOKEN_FILE",
        "AWS_ROLE_ARN",
        "AWS_ROLE_SESSION_NAME",
        "AWS_EC2_METADATA_DISABLED",
        "AWS_EC2_METADATA_SERVICE_ENDPOINT",
        "AWS_EC2_METADATA_SERVICE_ENDPOINT_MODE",
    }
)

# Set by the operator only. env_overlay drops these keys from project and organization secrets.
_OPERATOR_ONLY_ENV = frozenset({S3_USE_CREDENTIAL_CHAIN_ENV})

# Process values of keys that an active env_overlay replaced: the operator's own environment.
_values_before_overlay: dict[str, str | None] = {}


@contextmanager
def env_overlay(updates: dict[str, str]) -> Iterator[None]:
    """Temporarily set process env keys from ``updates``, then restore prior values.

    Operator-only keys (the credential-chain opt-in) are never written: overlay values come from
    project and organization secrets, and the opt-in must stay the process value.
    """
    updates = {k: v for k, v in updates.items() if k not in _OPERATOR_ONLY_ENV}
    keys = list(updates.keys())
    previous: dict[str, str | None] = {k: os.environ.get(k) for k in keys}
    # Record the outermost process value, so the chain path can see what an overlay changed.
    recorded = [k for k in keys if k not in _values_before_overlay]
    for key in recorded:
        _values_before_overlay[key] = previous[key]
    try:
        for key, value in updates.items():
            os.environ[key] = value
        yield
    finally:
        for key in keys:
            prev = previous.get(key)
            if prev is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = prev
        for key in recorded:
            _values_before_overlay.pop(key, None)


def s3_credential_chain_enabled() -> bool:
    """True when the operator opted in to the AWS credential chain for flow S3.

    env_overlay never writes this key, so a project or organization secret with this name can
    neither turn the chain on nor turn it off.
    """
    return _env(S3_USE_CREDENTIAL_CHAIN_ENV).lower() in _TRUTHY


def s3_client_from_env(*, missing_credentials_message: str) -> Any:
    """S3 client for flow input, output, and batch listing.

    Saved or set access keys always win. When ``BACKFIELD_S3_ROLE_ARN`` is set, assume that role
    with the long-lived access key and secret. A stored session token is not part of that source
    identity. Temporary credentials stay on the returned client.

    With no access keys and ``BACKFIELD_S3_USE_CREDENTIAL_CHAIN`` on, the AWS credential chain
    (shared profile such as AWS SSO, or instance/task role) is the source identity:
    the client uses it directly, or uses it to assume ``BACKFIELD_S3_ROLE_ARN`` when that is set.
    """
    access_key = _env("AWS_ACCESS_KEY_ID")
    secret_key = _env("AWS_SECRET_ACCESS_KEY")
    session_token = _env("AWS_SESSION_TOKEN")
    role_arn = _env(S3_ROLE_ARN_ENV)
    has_keys = bool(access_key and secret_key)
    # Only one of the pair set is a misconfiguration: report it, do not fall back to the chain.
    no_keys = not access_key and not secret_key

    if no_keys and s3_credential_chain_enabled():
        return _s3_client_from_credential_chain(
            role_arn=role_arn,
            missing_credentials_message=missing_credentials_message,
        )

    if role_arn:
        if not has_keys:
            raise ValueError(
                "AWS_ACCESS_KEY_ID and AWS_SECRET_ACCESS_KEY must be set "
                f"to assume {S3_ROLE_ARN_ENV}."
            )
        return _s3_client_for_assumed_role(
            sts_client_factory=lambda: boto3.client(
                "sts",
                aws_access_key_id=access_key,
                aws_secret_access_key=secret_key,
            ),
            role_arn=role_arn,
        )

    if not has_keys:
        raise ValueError(missing_credentials_message)
    client_kwargs: dict[str, str] = {
        "aws_access_key_id": access_key,
        "aws_secret_access_key": secret_key,
    }
    if session_token:
        client_kwargs["aws_session_token"] = session_token
    return boto3.client("s3", **client_kwargs)


def _env(name: str) -> str:
    return (os.environ.get(name) or "").strip()


def _credential_chain_session() -> boto3.Session:
    """Fresh session on the chain without its environment-keys step.

    Fresh: the boto3 default session caches whatever it resolved first, which could be another
    project's keys from an earlier env overlay. No environment keys: this path runs only when no
    keys are set, so that step could only pick up keys another overlay set in the meantime.
    """
    botocore_session = get_session()
    botocore_session.get_component("credential_provider").remove("env")
    return boto3.Session(botocore_session=botocore_session)


def _overlaid_chain_settings() -> list[str]:
    """Chain-steering settings that an active env_overlay changed."""
    return sorted(
        key
        for key in _CHAIN_STEERING_ENV
        if key in _values_before_overlay and os.environ.get(key) != _values_before_overlay[key]
    )


def _s3_client_from_credential_chain(*, role_arn: str, missing_credentials_message: str) -> Any:
    session = _chain_session_with_credentials(
        missing_credentials_message=missing_credentials_message
    )
    if role_arn:
        # The chain identity (with its session token, if any) is the AssumeRole source.
        return _s3_client_for_assumed_role(
            sts_client_factory=lambda: session.client("sts"),
            role_arn=role_arn,
        )
    return session.client("s3")


def _chain_session_with_credentials(*, missing_credentials_message: str) -> boto3.Session:
    """Chain session whose credentials resolve now, so a missing identity is a clear ``ValueError``.

    Without this, the client is created anyway and the first request raises
    ``NoCredentialsError``, which is not a ``ClientError`` and escapes the callers' handling.
    A named profile that does not exist (``ProfileNotFound``) fails here too. Saved secrets that
    would steer the chain (for example ``AWS_PROFILE``) are refused.
    """
    chain_hint = (
        f"{S3_USE_CREDENTIAL_CHAIN_ENV} is on, but the AWS credential chain "
        "(shared profile or instance role)"
    )
    steered = _overlaid_chain_settings()
    if steered:
        raise ValueError(
            f"{missing_credentials_message} {S3_USE_CREDENTIAL_CHAIN_ENV} is on, but saved "
            f"secrets set {', '.join(steered)}. The AWS credential chain uses only the "
            "process's own AWS settings; remove those secrets or save access keys."
        )
    try:
        session = _credential_chain_session()
        credentials = session.get_credentials()
        if credentials is not None:
            credentials.get_frozen_credentials()
    except BotoCoreError as exc:
        raise ValueError(
            f"{missing_credentials_message} {chain_hint} could not load credentials: {exc}"
        ) from exc
    if credentials is None:
        raise ValueError(f"{missing_credentials_message} {chain_hint} found no credentials.")
    return session


def _assume_role_metadata(*, sts_client: Any, role_arn: str) -> dict[str, str]:
    response = sts_client.assume_role(RoleArn=role_arn, RoleSessionName=ROLE_SESSION_NAME)
    credentials = response["Credentials"]
    expiry = credentials["Expiration"]
    expiry_time = expiry.isoformat() if isinstance(expiry, datetime) else str(expiry)
    return {
        "access_key": str(credentials["AccessKeyId"]),
        "secret_key": str(credentials["SecretAccessKey"]),
        "token": str(credentials["SessionToken"]),
        "expiry_time": expiry_time,
    }


def _s3_client_for_assumed_role(*, sts_client_factory: Callable[[], Any], role_arn: str) -> Any:
    """S3 client on refreshable AssumeRole credentials.

    With saved keys, the STS client gets explicit keys only. It does not get AWS_SESSION_TOKEN:
    that value is either unrelated temporary credentials or empty when the role is what mints
    them.
    """

    def refresh() -> dict[str, str]:
        return _assume_role_metadata(sts_client=sts_client_factory(), role_arn=role_arn)

    # botocore has no public setter for a refreshable credential provider.
    session = get_session()
    session._credentials = RefreshableCredentials.create_from_metadata(
        metadata=refresh(),
        refresh_using=refresh,
        method="sts-assume-role",
    )
    return boto3.Session(botocore_session=session).client("s3")
