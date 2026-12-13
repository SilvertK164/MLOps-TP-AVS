"""Pruebas del cálculo de drift por PSI."""

import pandas as pd

from burnout.config import FEATURE_COLUMNS, PSI_DRIFT
from burnout.monitoring import class_shares, drift_report, psi, should_retrain


def test_misma_distribucion_tiene_psi_cercano_a_cero():
    expected = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0], name="Weekly_GenAI_Hours")
    actual = expected.copy()
    assert psi(expected, actual) < 0.001


def test_variable_numerica_corrida_tiene_drift():
    expected = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0], name="Weekly_GenAI_Hours")
    actual = expected + 10
    assert psi(expected, actual) > 0.25


def test_categorica_con_otras_proporciones_tiene_drift():
    expected = pd.Series(["STEM"] * 8 + ["Arts"] * 2, name="Major_Category")
    actual = pd.Series(["STEM"] * 2 + ["Arts"] * 8, name="Major_Category")
    assert psi(expected, actual) > 0


def test_drift_report_devuelve_una_clave_por_feature():
    reference = pd.DataFrame({column: [0, 1, 0, 1] for column in FEATURE_COLUMNS})
    batch = reference.copy()
    report = drift_report(reference, batch)
    assert set(report) == set(FEATURE_COLUMNS)


def test_class_shares_suma_uno():
    predictions = pd.DataFrame({"Burnout_Risk_Pred": ["Low", "Low", "Medium", "High"]})
    shares = class_shares(predictions)
    assert shares == {"Low": 0.5, "Medium": 0.25, "High": 0.25}


def test_should_retrain_es_falso_sin_drift():
    assert not should_retrain({"Weekly_GenAI_Hours": PSI_DRIFT - 0.01})


def test_should_retrain_es_verdadero_con_drift():
    assert should_retrain({"Weekly_GenAI_Hours": PSI_DRIFT + 0.01})


def test_should_retrain_no_reentrena_en_el_umbral():
    assert not should_retrain({"Weekly_GenAI_Hours": PSI_DRIFT})
