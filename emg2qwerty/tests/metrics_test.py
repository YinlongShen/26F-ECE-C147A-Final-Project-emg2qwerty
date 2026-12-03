from emg2qwerty.data import LabelData
from emg2qwerty.metrics import CharacterErrorRates, model_error_counts


def test_model_error_counts_missing_and_extra_key() -> None:
    # The model missed "b": a deletion by the model.
    assert model_error_counts("a", "ab") == {"I": 0, "D": 1, "S": 0, "N": 2}
    # The model typed an extra "c": an insertion by the model.
    assert model_error_counts("abc", "ab") == {"I": 1, "D": 0, "S": 0, "N": 2}
    assert model_error_counts("ax", "ab") == {"I": 0, "D": 0, "S": 1, "N": 2}


def test_logged_ier_der_are_swapped_relative_to_the_model() -> None:
    """The released metric names edits of prediction -> target, so its IER is the
    model's deletion rate. scripts/collect_results.py relies on this to swap them."""
    metric = CharacterErrorRates()
    metric.update(LabelData.from_str("a"), LabelData.from_str("ab"))  # model missed a key
    rates = metric.compute()
    assert rates["IER"] == 50.0 and rates["DER"] == 0.0 and rates["CER"] == 50.0
