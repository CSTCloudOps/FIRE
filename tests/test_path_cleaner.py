from src.data.path_cleaner import clean_asn_path, compress_consecutive_duplicates, path_to_edges


def test_compress_consecutive_duplicates():
    assert compress_consecutive_duplicates(["AS1", "AS1", "AS2", "AS2", "AS3"]) == ["AS1", "AS2", "AS3"]


def test_clean_asn_path_min_len():
    assert clean_asn_path(["AS1", "AS1", "AS_UNKNOWN", "AS2"], min_len=2) == ["AS1", "AS2"]
    assert clean_asn_path(["AS1"], min_len=2) == []


def test_path_to_edges():
    assert path_to_edges(["AS1", "AS2", "AS3"]) == [("AS1", "AS2"), ("AS2", "AS3")]
