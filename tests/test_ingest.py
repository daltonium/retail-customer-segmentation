from src.ingest import sha256_of_file


def test_sha256_is_stable(tmp_path):
    f = tmp_path / "a.txt"
    f.write_bytes(b"hello")
    assert sha256_of_file(f) == sha256_of_file(f)
    assert len(sha256_of_file(f)) == 64