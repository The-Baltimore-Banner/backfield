"""Flow S3 client: direct keys, AssumeRole with a role ARN, or the opt-in credential chain."""

from __future__ import annotations

from datetime import UTC, datetime
from unittest.mock import MagicMock, patch

import pytest
from agate_runtime.s3_credentials import ROLE_SESSION_NAME, s3_client_from_env
from botocore.exceptions import NoCredentialsError, ProfileNotFound, TokenRetrievalError

_MISSING = "AWS_ACCESS_KEY_ID and AWS_SECRET_ACCESS_KEY must be set."


def _clear_s3_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in (
        "AWS_ACCESS_KEY_ID",
        "AWS_SECRET_ACCESS_KEY",
        "AWS_SESSION_TOKEN",
        "BACKFIELD_S3_ROLE_ARN",
        "BACKFIELD_S3_USE_CREDENTIAL_CHAIN",
        # Keep the real shared profile (for example AWS SSO) out of every test.
        "AWS_PROFILE",
        "AWS_DEFAULT_PROFILE",
    ):
        monkeypatch.delenv(name, raising=False)


def test_direct_keys_skip_assume_role(monkeypatch: pytest.MonkeyPatch) -> None:
    _clear_s3_env(monkeypatch)
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "ak")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "sk")
    monkeypatch.setenv("AWS_SESSION_TOKEN", "tok")
    monkeypatch.setenv("BACKFIELD_S3_ROLE_ARN", "  ")

    fake_s3 = MagicMock()
    with patch("agate_runtime.s3_credentials.boto3.client", return_value=fake_s3) as client:
        result = s3_client_from_env(missing_credentials_message=_MISSING)

    assert result is fake_s3
    client.assert_called_once_with(
        "s3",
        aws_access_key_id="ak",
        aws_secret_access_key="sk",
        aws_session_token="tok",
    )


def test_role_arn_assumes_with_long_lived_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    _clear_s3_env(monkeypatch)
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "ak")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "sk")
    monkeypatch.setenv("AWS_SESSION_TOKEN", "stored-token")
    role_arn = "arn:aws:iam::123456789012:role/example-input-access"
    monkeypatch.setenv("BACKFIELD_S3_ROLE_ARN", role_arn)

    expiry = datetime(2099, 1, 1, tzinfo=UTC)
    fake_sts = MagicMock()
    fake_sts.assume_role.return_value = {
        "Credentials": {
            "AccessKeyId": "ASIATEMP",
            "SecretAccessKey": "temp-secret",
            "SessionToken": "temp-token",
            "Expiration": expiry,
        }
    }
    fake_s3 = MagicMock()

    def client_side(service: str, **kwargs: str) -> MagicMock:
        assert service == "sts"
        assert kwargs["aws_access_key_id"] == "ak"
        assert kwargs["aws_secret_access_key"] == "sk"
        assert "aws_session_token" not in kwargs
        return fake_sts

    session_cls = MagicMock()
    session_cls.return_value.client.return_value = fake_s3
    with (
        patch("agate_runtime.s3_credentials.boto3.client", side_effect=client_side),
        patch("agate_runtime.s3_credentials.boto3.Session", session_cls),
    ):
        result = s3_client_from_env(missing_credentials_message=_MISSING)
        botocore_session = session_cls.call_args.kwargs["botocore_session"]
        credentials = botocore_session.get_credentials()
        assert credentials is not None
        frozen = credentials.get_frozen_credentials()
        assert frozen.access_key == "ASIATEMP"
        assert frozen.token == "temp-token"

    assert result is fake_s3
    fake_sts.assume_role.assert_called_once_with(
        RoleArn=role_arn,
        RoleSessionName=ROLE_SESSION_NAME,
    )


def test_role_arn_without_keys_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    _clear_s3_env(monkeypatch)
    monkeypatch.setenv("BACKFIELD_S3_ROLE_ARN", "arn:aws:iam::1:role/example")

    with pytest.raises(ValueError, match="BACKFIELD_S3_ROLE_ARN"):
        s3_client_from_env(missing_credentials_message=_MISSING)


def test_missing_keys_use_caller_message(monkeypatch: pytest.MonkeyPatch) -> None:
    _clear_s3_env(monkeypatch)

    with pytest.raises(ValueError, match="for S3Input"):
        s3_client_from_env(missing_credentials_message="keys required for S3Input")


# --- Opt-in AWS credential chain (BACKFIELD_S3_USE_CREDENTIAL_CHAIN) ---------------------------


def _chain_session(*, credentials: object | None = None) -> MagicMock:
    """Fake boto3.Session for the credential chain; ``get_credentials`` returns ``credentials``."""
    session = MagicMock(name="chain_session")
    session.get_credentials.return_value = credentials
    return session


def _resolved_credentials() -> MagicMock:
    return MagicMock(name="chain_credentials")


@pytest.mark.parametrize("flag", ["1", "true", "YES", " yes "])
def test_chain_opt_in_without_keys_uses_credential_chain(
    monkeypatch: pytest.MonkeyPatch, flag: str
) -> None:
    _clear_s3_env(monkeypatch)
    monkeypatch.setenv("BACKFIELD_S3_USE_CREDENTIAL_CHAIN", flag)
    session = _chain_session(credentials=_resolved_credentials())

    with (
        patch("agate_runtime.s3_credentials.boto3.Session", return_value=session) as session_cls,
        patch("agate_runtime.s3_credentials.boto3.client") as static_client,
    ):
        result = s3_client_from_env(missing_credentials_message=_MISSING)

    assert result is session.client.return_value
    session_cls.assert_called_once_with()
    session.client.assert_called_once_with("s3")
    session.get_credentials.return_value.get_frozen_credentials.assert_called_once_with()
    static_client.assert_not_called()


@pytest.mark.parametrize("flag", ["", "0", "false", "no", "on"])
def test_chain_not_opted_in_keeps_missing_keys_error(
    monkeypatch: pytest.MonkeyPatch, flag: str
) -> None:
    _clear_s3_env(monkeypatch)
    if flag:
        monkeypatch.setenv("BACKFIELD_S3_USE_CREDENTIAL_CHAIN", flag)

    with patch("agate_runtime.s3_credentials.boto3.Session") as session_cls:
        with pytest.raises(ValueError) as excinfo:
            s3_client_from_env(missing_credentials_message=_MISSING)

    assert str(excinfo.value) == _MISSING
    session_cls.assert_not_called()


def test_chain_opt_in_keeps_saved_keys_first(monkeypatch: pytest.MonkeyPatch) -> None:
    """Pairs with test_direct_keys_skip_assume_role: the opt-in does not change the key path."""
    _clear_s3_env(monkeypatch)
    monkeypatch.setenv("BACKFIELD_S3_USE_CREDENTIAL_CHAIN", "1")
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "ak")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "sk")
    monkeypatch.setenv("AWS_SESSION_TOKEN", "tok")

    fake_s3 = MagicMock()
    with (
        patch("agate_runtime.s3_credentials.boto3.client", return_value=fake_s3) as client,
        patch("agate_runtime.s3_credentials.boto3.Session") as session_cls,
    ):
        result = s3_client_from_env(missing_credentials_message=_MISSING)

    assert result is fake_s3
    client.assert_called_once_with(
        "s3",
        aws_access_key_id="ak",
        aws_secret_access_key="sk",
        aws_session_token="tok",
    )
    session_cls.assert_not_called()


def test_chain_opt_in_keeps_role_arn_with_saved_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    """Pairs with test_role_arn_assumes_with_long_lived_keys: saved keys stay the source."""
    _clear_s3_env(monkeypatch)
    monkeypatch.setenv("BACKFIELD_S3_USE_CREDENTIAL_CHAIN", "true")
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "ak")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "sk")
    role_arn = "arn:aws:iam::123456789012:role/example-input-access"
    monkeypatch.setenv("BACKFIELD_S3_ROLE_ARN", role_arn)

    fake_sts = MagicMock()
    fake_sts.assume_role.return_value = {
        "Credentials": {
            "AccessKeyId": "ASIATEMP",
            "SecretAccessKey": "temp-secret",
            "SessionToken": "temp-token",
            "Expiration": datetime(2099, 1, 1, tzinfo=UTC),
        }
    }
    sts_calls: list[dict[str, str]] = []

    def client_side(service: str, **kwargs: str) -> MagicMock:
        assert service == "sts"
        sts_calls.append(kwargs)
        return fake_sts

    session_cls = MagicMock()
    with (
        patch("agate_runtime.s3_credentials.boto3.client", side_effect=client_side),
        patch("agate_runtime.s3_credentials.boto3.Session", session_cls),
    ):
        s3_client_from_env(missing_credentials_message=_MISSING)

    assert sts_calls == [{"aws_access_key_id": "ak", "aws_secret_access_key": "sk"}]
    # Only the assumed-role wrapper session; no bare chain session.
    assert all("botocore_session" in call.kwargs for call in session_cls.call_args_list)


def test_chain_opt_in_with_role_arn_assumes_from_chain(monkeypatch: pytest.MonkeyPatch) -> None:
    """Pairs with test_role_arn_without_keys_raises: opted in, the chain is the role source."""
    _clear_s3_env(monkeypatch)
    monkeypatch.setenv("BACKFIELD_S3_USE_CREDENTIAL_CHAIN", "1")
    role_arn = "arn:aws:iam::123456789012:role/example-input-access"
    monkeypatch.setenv("BACKFIELD_S3_ROLE_ARN", role_arn)

    fake_sts = MagicMock()
    fake_sts.assume_role.return_value = {
        "Credentials": {
            "AccessKeyId": "ASIACHAIN",
            "SecretAccessKey": "chain-secret",
            "SessionToken": "chain-role-token",
            "Expiration": datetime(2099, 1, 1, tzinfo=UTC),
        }
    }
    chain = _chain_session(credentials=_resolved_credentials())
    chain.client.return_value = fake_sts
    wrapper = MagicMock(name="assumed_role_session")

    def session_side(**kwargs: object) -> MagicMock:
        return wrapper if "botocore_session" in kwargs else chain

    with (
        patch("agate_runtime.s3_credentials.boto3.Session", side_effect=session_side) as cls,
        patch("agate_runtime.s3_credentials.boto3.client") as static_client,
    ):
        result = s3_client_from_env(missing_credentials_message=_MISSING)
        botocore_session = cls.call_args.kwargs["botocore_session"]
        frozen = botocore_session.get_credentials().get_frozen_credentials()
        assert frozen.access_key == "ASIACHAIN"
        assert frozen.token == "chain-role-token"

    assert result is wrapper.client.return_value
    chain.client.assert_called_once_with("sts")
    fake_sts.assume_role.assert_called_once_with(
        RoleArn=role_arn,
        RoleSessionName=ROLE_SESSION_NAME,
    )
    static_client.assert_not_called()


def test_chain_opt_in_with_no_chain_credentials_raises_clear_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_s3_env(monkeypatch)
    monkeypatch.setenv("BACKFIELD_S3_USE_CREDENTIAL_CHAIN", "1")
    session = _chain_session(credentials=None)

    with patch("agate_runtime.s3_credentials.boto3.Session", return_value=session):
        with pytest.raises(ValueError) as excinfo:
            s3_client_from_env(missing_credentials_message="keys required for S3Input")

    message = str(excinfo.value)
    assert message.startswith("keys required for S3Input")
    assert "BACKFIELD_S3_USE_CREDENTIAL_CHAIN" in message
    assert "found no credentials" in message
    session.client.assert_not_called()


@pytest.mark.parametrize(
    "error",
    [NoCredentialsError(), TokenRetrievalError(provider="sso", error_msg="token expired")],
)
def test_chain_opt_in_turns_credential_load_errors_into_value_errors(
    monkeypatch: pytest.MonkeyPatch, error: Exception
) -> None:
    _clear_s3_env(monkeypatch)
    monkeypatch.setenv("BACKFIELD_S3_USE_CREDENTIAL_CHAIN", "1")
    credentials = _resolved_credentials()
    credentials.get_frozen_credentials.side_effect = error
    session = _chain_session(credentials=credentials)

    with patch("agate_runtime.s3_credentials.boto3.Session", return_value=session):
        with pytest.raises(ValueError, match="could not load credentials") as excinfo:
            s3_client_from_env(missing_credentials_message=_MISSING)

    assert str(excinfo.value).startswith(_MISSING)
    session.client.assert_not_called()


@pytest.mark.parametrize("present", ["AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY"])
def test_chain_opt_in_with_partial_keys_keeps_missing_keys_error(
    monkeypatch: pytest.MonkeyPatch, present: str
) -> None:
    _clear_s3_env(monkeypatch)
    monkeypatch.setenv("BACKFIELD_S3_USE_CREDENTIAL_CHAIN", "1")
    monkeypatch.setenv(present, "only-half")

    with patch("agate_runtime.s3_credentials.boto3.Session") as session_cls:
        with pytest.raises(ValueError) as excinfo:
            s3_client_from_env(missing_credentials_message=_MISSING)

    assert str(excinfo.value) == _MISSING
    session_cls.assert_not_called()


def test_chain_opt_in_with_unknown_profile_raises_clear_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_s3_env(monkeypatch)
    monkeypatch.setenv("BACKFIELD_S3_USE_CREDENTIAL_CHAIN", "1")

    with patch(
        "agate_runtime.s3_credentials.boto3.Session",
        side_effect=ProfileNotFound(profile="missing-profile"),
    ):
        with pytest.raises(ValueError, match="could not load credentials") as excinfo:
            s3_client_from_env(missing_credentials_message=_MISSING)

    assert str(excinfo.value).startswith(_MISSING)
    assert "missing-profile" in str(excinfo.value)
