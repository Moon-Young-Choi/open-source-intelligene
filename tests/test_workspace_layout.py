from open_source_intelligene.paths import FORKS_ROOT, PROJECT_ROOT, fork_path


def test_project_root_contains_pyproject() -> None:
    assert (PROJECT_ROOT / "pyproject.toml").is_file()


def test_expected_adjacent_forks_exist() -> None:
    assert (fork_path("KoBigBird") / ".git").exists()
    assert (fork_path("PatchTST") / ".git").exists()
    assert FORKS_ROOT.is_dir()
