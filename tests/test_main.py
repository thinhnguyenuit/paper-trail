from pytest import CaptureFixture

from paper_trail import main


def test_main_prints_greeting(capsys: CaptureFixture[str]) -> None:
    main()
    captured = capsys.readouterr()
    assert captured.out == "Hello from paper-trail!\n"
