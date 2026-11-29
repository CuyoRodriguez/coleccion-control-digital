import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd
from streamlit.testing.v1 import AppTest

from dmaic_data import (
    DOWNTIME,
    GROUP_FIELDS,
    OPERATING_TIME,
    aggregate_pareto,
    aggregate_time_by_group,
    load_dmaic_data,
    top_amef_risks,
)


class DmaicDataTests(unittest.TestCase):
    def test_static_summary_preserves_validated_values_without_file_io(self):
        load_dmaic_data.clear()
        with patch("builtins.open", side_effect=AssertionError("Unexpected file read")):
            data = load_dmaic_data()
        for group in GROUP_FIELDS:
            with self.subTest(group=group):
                times = aggregate_time_by_group(data["times_by_group"][group], group)
                self.assertEqual(times[OPERATING_TIME].sum(), 4470)
                self.assertEqual(times[DOWNTIME].sum(), 915)
                self.assertEqual(data["pilot_downtime_minutes"], times[DOWNTIME].sum())
                total_minutes = times[OPERATING_TIME].sum() + times[DOWNTIME].sum()
                self.assertEqual(data["pilot_total_minutes"], total_minutes)
                self.assertAlmostEqual(
                    data["pilot_inactivity_rate"], times[DOWNTIME].sum() / total_minutes * 100
                )
                pareto = aggregate_pareto(data["times_by_group"][group], group)
                self.assertTrue(pareto[DOWNTIME].is_monotonic_decreasing)
                self.assertEqual(pareto.iloc[-1]["Porcentaje acumulado (%)"], 100)
        self.assertEqual(top_amef_risks(data["amef"])["NPR inicial"].tolist(), [720, 560, 450])
        self.assertEqual(data["target_inactivity_rate"], 11.875)
        self.assertAlmostEqual(
            data["pilot_target_gap_pp"],
            data["pilot_inactivity_rate"] - data["target_inactivity_rate"],
        )
        self.assertEqual(
            data["measurement_system"],
            {
                "grr_percentage": 28.38,
                "tolerance_percentage": 64.35,
                "distinct_categories": 4,
                "operator_difference_minutes": 3.13,
                "operator_p_value_display": "<0.001",
            },
        )

    def test_vsm_flow_and_pce_classification(self):
        vsm = load_dmaic_data()["value_stream_map"]
        self.assertEqual(len(vsm["stages"]), 7)
        self.assertEqual(vsm["queue_wait_hours"], (24, 48))
        self.assertEqual(vsm["reported_value_added_minutes"], 72)
        self.assertEqual(vsm["provisional_value_added_minutes"], 60)
        self.assertAlmostEqual(vsm["reported_pce_bounds"][0], 72 / (72 + 2880) * 100)
        self.assertAlmostEqual(vsm["reported_pce_bounds"][1], 72 / (72 + 1440) * 100)
        self.assertAlmostEqual(
            vsm["provisional_pce_bounds"][0], 60 / (60 + 12 + 2880) * 100
        )
        self.assertAlmostEqual(
            vsm["provisional_pce_bounds"][1], 60 / (60 + 12 + 1440) * 100
        )
        self.assertLess(vsm["reported_pce_bounds"][1], 5)
        self.assertLess(vsm["provisional_pce_bounds"][1], 5)
        self.assertIn("cotejaron con el reporte PDF", vsm["source_note"])

    def test_pareto_order_accumulation_and_zero_total(self):
        times = pd.DataFrame(
            {"Tipo Equipo": ["A", "B", "A", "C"], DOWNTIME: [4, 3, 3, 2]}
        )
        result = aggregate_pareto(times, "Tipo Equipo")
        self.assertEqual(result["Tipo Equipo"].tolist(), ["A", "B", "C"])
        self.assertEqual(result[DOWNTIME].tolist(), [7, 3, 2])
        self.assertAlmostEqual(result.iloc[0]["Porcentaje acumulado (%)"], 700 / 12)
        self.assertAlmostEqual(result.iloc[1]["Porcentaje acumulado (%)"], 1000 / 12)
        self.assertEqual(result.iloc[2]["Porcentaje acumulado (%)"], 100)
        times[DOWNTIME] = 0
        zero = aggregate_pareto(times, "Tipo Equipo")
        self.assertEqual(zero["Porcentaje acumulado (%)"].tolist(), [0, 0, 0])

    def test_time_totals_group_duplicates(self):
        times = pd.DataFrame(
            {
                "Equipo Reservado": ["A", "B", "A"],
                OPERATING_TIME: [10, 4, 5],
                DOWNTIME: [2, 1, 3],
            }
        )
        result = aggregate_time_by_group(times, "Equipo Reservado")
        self.assertEqual(result[OPERATING_TIME].tolist(), [15, 4])
        self.assertEqual(result[DOWNTIME].tolist(), [5, 1])

    def test_invalid_numeric_fields_and_group_are_explicit_errors(self):
        for value in ("invalid", None, -1, float("inf")):
            with self.subTest(value=value):
                frame = pd.DataFrame({"Tipo Equipo": ["A"], DOWNTIME: [value]})
                with self.assertRaises(ValueError):
                    aggregate_pareto(frame, "Tipo Equipo")
        with self.assertRaisesRegex(ValueError, "agrupación"):
            aggregate_pareto(pd.DataFrame(), "Other")

    def test_top_three_orders_initial_npr_and_excludes_empty_risks(self):
        amef = pd.DataFrame(
            {
                "Descripción": ["Proceso B", "Proceso A", "", "Proceso C"],
                "Modo de falla": ["Falla B", "Falla A", "", "Falla C"],
                "Causa": ["Causa B", "Causa A", "", "Causa C"],
                "NPR inicial": [70, 90, 100, 80],
                "NPR posterior": [200, 1, 999, 3],
            }
        )
        result = top_amef_risks(amef)
        self.assertEqual(result["NPR inicial"].tolist(), [90, 80, 70])
        self.assertEqual(result["Descripción"].tolist(), ["Proceso A", "Proceso C", "Proceso B"])
        self.assertNotIn("NPR posterior", result.columns)

    def test_cached_summary_isolated_from_caller_mutation(self):
        first = load_dmaic_data()
        first["times_by_group"]["Tipo Equipo"].iloc[0, 1] = 0
        first["charter_summary"]["problema"] = ""
        second = load_dmaic_data()
        self.assertEqual(second["times_by_group"]["Tipo Equipo"][OPERATING_TIME].sum(), 4470)
        self.assertNotEqual(second["charter_summary"]["problema"], "")

    def test_native_navigation_tabs_filters_and_return(self):
        root = Path(__file__).resolve().parent.parent
        app = AppTest.from_file(str(root / "app.py"), default_timeout=60).run()
        self.assertFalse(app.exception)
        app.switch_page("pages/10_Six_Sigma.py").run()
        self.assertFalse(app.exception)
        self.assertFalse(app.text_input)
        self.assertFalse(app.get("link_button"))
        self.assertEqual(
            [tab.label for tab in app.tabs],
            ["Datos y análisis", "Acciones propuestas y control"],
        )
        self.assertEqual(len(app.tabs[0].get("plotly_chart")), 4)
        analysis_metrics = {
            metric.label: metric.value for metric in app.tabs[0].metric
        }
        self.assertEqual(
            analysis_metrics["Inactividad en la muestra piloto (sep. 2026)"],
            "16.99%",
        )
        self.assertEqual(analysis_metrics["Referencia histórica (semestre)"], "23.75%")
        self.assertEqual(analysis_metrics["Brecha entre el piloto y la meta"], "5.12 p.p.")
        self.assertEqual(analysis_metrics["Variación atribuida a la medición"], "28.38%")
        self.assertEqual(analysis_metrics["Rango de tolerancia consumido"], "64.35%")
        self.assertEqual(analysis_metrics["Niveles que puede distinguir"], "4")
        self.assertEqual(
            [metric.value for metric in app.tabs[0].metric[-3:]],
            ["72 min", "24–48 h", "2.03–3.97%"],
        )
        self.assertEqual(
            [
                next(
                    metric.delta
                    for metric in app.tabs[0].metric
                    if metric.label == "Inactividad en la muestra piloto (sep. 2026)"
                ),
                next(
                    metric.delta
                    for metric in app.tabs[0].metric
                    if metric.label == "Referencia histórica (semestre)"
                ),
            ],
            [
                "915 min perdidos de 5,385 min totales",
                "Meta: 11.88% (la mitad del histórico)",
            ],
        )
        analysis_copy = "\n".join(
            element.value
            for collection in (app.tabs[0].caption, app.tabs[0].markdown)
            for element in collection
        )
        self.assertIn("periodos distintos", analysis_copy)
        self.assertIn("repetir la prueba", analysis_copy)
        self.assertEqual(
            [metric.value for metric in app.tabs[1].metric],
            ["2.21", "237,500", "4.0", "6,210"],
        )
        self.assertEqual(
            app.tabs[1].subheader[0].value,
            "Acciones recomendadas a partir del análisis de fallas (AMEF)",
        )
        self.assertEqual(
            [expander.label for expander in app.tabs[1].expander],
            [
                "Evitar reservas excesivas",
                "Revisar el material de impresión 3D",
                "Simular el programa CNC antes de fabricar",
            ],
        )
        action_descriptions = [
            expander.markdown[0].value for expander in app.tabs[1].expander
        ]
        self.assertIn("límite de tiempo", action_descriptions[0])
        self.assertIn("Pesar el carrete", action_descriptions[1])
        self.assertIn("herramienta de simulación", action_descriptions[2])
        self.assertIn("no acciones implementadas", app.tabs[1].caption[0].value)
        control_copy = "\n".join(element.value for element in app.tabs[1].markdown)
        self.assertIn("frecuencias propuestas, pendientes de validación", control_copy)
        self.assertIn("umbrales de intervención", control_copy)
        self.assertEqual(
            list(app.radio[0].options),
            ["Estado actual reportado", "Estado futuro propuesto"],
        )
        app.radio[0].set_value("Estado futuro propuesto").run()
        self.assertFalse(app.exception)
        self.assertEqual(app.tabs[0].metric[-1].value, "Por medir")
        self.assertEqual(len(app.tabs[0].get("plotly_chart")), 4)
        app.selectbox[0].set_value("Equipo Reservado").run()
        self.assertFalse(app.exception)
        self.assertEqual(len(app.get("plotly_chart")), 4)
        self.assertEqual(
            [metric.value for metric in app.tabs[0].metric[:2]],
            ["16.99%", "23.75%"],
        )
        app.button[0].click().run()
        self.assertFalse(app.exception)
        self.assertFalse(app.tabs)


if __name__ == "__main__":
    unittest.main()
