"""Test de integración: el pipeline completo con la API simulada."""

from crypto_pipeline import pipeline


def test_run_pipeline_end_to_end(monkeypatch, tmp_path, raw_markets):
    monkeypatch.setattr(pipeline, "fetch_markets", lambda per_page: raw_markets)
    db_path = tmp_path / "test.db"

    first = pipeline.run_pipeline(db_path=db_path)
    second = pipeline.run_pipeline(db_path=db_path)

    assert first == 2
    assert second == 0
