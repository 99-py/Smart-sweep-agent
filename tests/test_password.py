from utils.password_handler import hash_password, verify_password


def test_password_hash_and_verify():
    hashed = hash_password("123456")
    assert hashed != "123456"
    assert verify_password("123456", hashed) is True
    assert verify_password("wrong", hashed) is False
    assert verify_password("123456", "not-a-valid-bcrypt-hash") is False
