from fashion_retrieval.cli import build_parser


def test_index_command_parses():
    a = build_parser().parse_args(["index", "--limit", "50", "--no-captions"])
    assert a.command == "index"
    assert a.limit == 50
    assert a.no_captions


def test_search_command_parses():
    a = build_parser().parse_args(["search", "a red shirt", "-k", "3"])
    assert a.command == "search"
    assert a.query == "a red shirt"
    assert a.k == 3


def test_search_defaults_to_five():
    assert build_parser().parse_args(["search", "x"]).k == 5


def test_evaluate_command_parses():
    assert build_parser().parse_args(["evaluate"]).command == "evaluate"
