from __future__ import annotations

import pytest

from secforge.cli import build_parser


def test_meta_cli_has_all_commands() -> None:
    parser = build_parser()
    for command in ("prepare", "train", "merge", "eval", "chat", "serve"):
        namespace = parser.parse_args([command])
        assert namespace.command == command
        assert callable(namespace.func)


def test_meta_cli_requires_command() -> None:
    parser = build_parser()
    with pytest.raises(SystemExit) as excinfo:
        parser.parse_args([])
    assert excinfo.value.code == 2


def test_meta_cli_exposes_version_flag() -> None:
    parser = build_parser()
    seen = [
        action
        for action in parser._actions
        if getattr(action, "option_strings", None) and "--version" in action.option_strings
    ]
    assert len(seen) == 1


def test_each_subcommand_builds_parser() -> None:
    from secforge.chat import build_parser as chat_build_parser
    from secforge.data.prepare import build_parser as prepare_build_parser
    from secforge.evaluate import build_parser as eval_build_parser
    from secforge.merge import build_parser as merge_build_parser
    from secforge.serve.runtime import build_parser as serve_build_parser
    from secforge.train import build_parser as train_build_parser

    for build in (
        prepare_build_parser,
        train_build_parser,
        merge_build_parser,
        eval_build_parser,
        chat_build_parser,
        serve_build_parser,
    ):
        build()
