from financial_forecasting.features import build_features
from financial_forecasting.ingest import sample_source_data


def test_sample_source_data_has_rows():
    assert not sample_source_data().empty


def test_feature_builder_is_callable():
    assert callable(build_features)
