from html import escape
from pathlib import Path

import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from dmaic_data import (
    DOWNTIME,
    OPERATING_TIME,
    DmaicData,
    ValueStreamData,
    aggregate_pareto,
    aggregate_time_by_group,
    load_dmaic_data,
    top_amef_risks,
)


DARK_GREEN = "#1B5E20"
GREEN = "#2E7D32"
LIGHT_GREEN = "#4CAF50"
PALE_GREEN = "#F1F8E9"

st.set_page_config(page_title="Proyecto Six Sigma | DMAIC", layout="wide")
css_path = Path(__file__).resolve().parent.parent / "assets" / "style.css"
st.markdown(
    f"<style>{css_path.read_text(encoding='utf-8')}</style>",
    unsafe_allow_html=True,
)
st.markdown(
    rf"""
    <style>
    :root {{
        --dmaic-dark: {DARK_GREEN};
        --dmaic-green: {GREEN};
        --dmaic-light: {LIGHT_GREEN};
        --dmaic-pale: {PALE_GREEN};
    }}
    [data-testid="stAppViewContainer"] {{
        background: linear-gradient(180deg, #f8fbf7 0%, #ffffff 40%);
    }}
    [data-testid="stSidebar"] {{
        background-color: #EAF3EA;
        border-right: 1px solid #dce8dc;
    }}
    [data-testid="stSidebar"] h1,
    [data-testid="stSidebar"] h2,
    [data-testid="stSidebar"] h3,
    [data-testid="stSidebar"] p,
    [data-testid="stSidebar"] span,
    [data-testid="stSidebar"] button,
    [data-testid="stSidebar"] label,
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"],
    [data-testid="stSidebar"] [data-testid="stCaptionContainer"] {{
        color: var(--dmaic-dark);
    }}
    h1, h2, h3, h4 {{
        color: var(--dmaic-dark);
    }}
    [data-testid="stTabs"] [role="tab"][aria-selected="true"] {{
        color: var(--dmaic-dark);
    }}
    [data-testid="stTabs"] [data-baseweb="tab-highlight"] {{
        background-color: var(--dmaic-green);
    }}
    [data-testid="stMetric"] {{
        background: var(--dmaic-pale);
        border: 1px solid #dce8dc;
        border-radius: 0.75rem;
        padding: 1rem;
    }}
    [data-testid="stTabs"] [data-testid="stMetricDelta"] [data-testid="stMarkdownContainer"],
    [data-testid="stTabs"] [data-testid="stMetricDelta"] p {{
        white-space: normal;
        overflow: visible;
        text-overflow: clip;
    }}
    </style>
    """,
    unsafe_allow_html=True,
)


def _render_operational_kpis(data: DmaicData) -> None:
    pilot, historical = st.columns(2)
    with pilot:
        st.metric(
            "Inactividad en la muestra piloto (sep. 2026)",
            f"{data['pilot_inactivity_rate']:.2f}%",
            delta=(
                f"{data['pilot_downtime_minutes']:,.0f} min perdidos de "
                f"{data['pilot_total_minutes']:,.0f} min totales"
            ),
            delta_color="off",
        )
        st.caption(
            "86 registros. Porcentaje de minutos detenidos respecto al tiempo "
            "total medido en esa muestra."
        )
    with historical:
        st.metric(
            "Referencia histórica (semestre)",
            f"{data['historical_inactivity_rate']:.2f}%",
            delta=(
                f"Meta: {data['target_inactivity_rate']:.2f}% "
                "(la mitad del histórico)"
            ),
            delta_color="normal",
        )
        st.caption(
            f"Objetivo exacto: {data['target_inactivity_rate']:.3f}%. "
            "Esta referencia resume un periodo distinto al piloto."
        )


def _render_charter_summary(data: DmaicData) -> None:
    st.subheader("Resumen del proyecto · Project Charter")
    summary = data["charter_summary"]
    for column, (heading, text) in zip(
        st.columns(3),
        (
            ("Problema", summary["problema"]),
            ("Objetivo", summary["objetivo"]),
            ("Alcance", summary["alcance"]),
        ),
    ):
        with column:
            with st.container(border=True):
                st.markdown(f"#### {heading}")
                st.write(text)


def _pareto_figure(data: DmaicData, group_by: str) -> go.Figure:
    pareto = aggregate_pareto(data["times_by_group"][group_by], group_by)
    figure = make_subplots(specs=[[{"secondary_y": True}]])
    figure.add_trace(
        go.Bar(
            x=pareto[group_by],
            y=pareto[DOWNTIME],
            name="Minutos de inactividad",
            marker_color=LIGHT_GREEN,
            hovertemplate=r"%{x}<br>%{y:,.0f} min<extra></extra>",
        ),
        secondary_y=False,
    )
    figure.add_trace(
        go.Scatter(
            x=pareto[group_by],
            y=pareto["Porcentaje acumulado (%)"],
            name="Porcentaje acumulado",
            mode="lines+markers",
            line={"color": DARK_GREEN, "width": 3},
            marker={"size": 8},
            hovertemplate=r"%{x}<br>%{y:.1f}%<extra></extra>",
        ),
        secondary_y=True,
    )
    figure.update_layout(
        template="plotly_white",
        height=360,
        margin={"l": 10, "r": 10, "t": 25, "b": 10},
        legend={"orientation": "h", "y": 1.12, "x": 0},
        hovermode="x unified",
    )
    figure.update_xaxes(title_text=group_by)
    figure.update_yaxes(title_text="Minutos", rangemode="tozero", secondary_y=False)
    figure.update_yaxes(title_text="Acumulado (%)", range=[0, 100], secondary_y=True)
    return figure


def _time_figure(data: DmaicData, group_by: str) -> go.Figure:
    totals = aggregate_time_by_group(data["times_by_group"][group_by], group_by)
    figure = go.Figure()
    for field, label, color in (
        (OPERATING_TIME, "Tiempo operativo", GREEN),
        (DOWNTIME, "Tiempo de inactividad", LIGHT_GREEN),
    ):
        figure.add_trace(
            go.Bar(
                x=totals[group_by],
                y=totals[field],
                name=label,
                marker_color=color,
                hovertemplate=r"%{x}<br>%{y:,.0f} min<extra></extra>",
            )
        )
    figure.update_layout(
        template="plotly_white",
        barmode="stack",
        height=360,
        margin={"l": 10, "r": 10, "t": 25, "b": 10},
        legend={"orientation": "h", "y": 1.12, "x": 0},
        yaxis={"title": "Minutos", "rangemode": "tozero"},
    )
    figure.update_xaxes(title_text=group_by)
    return figure


def _ctq_figure(data: DmaicData) -> go.Figure:
    labels = [
        "Histórico del semestre",
        "Muestra piloto · sep. 2026",
        "Meta del proyecto",
    ]
    values = [
        data["historical_inactivity_rate"],
        data["pilot_inactivity_rate"],
        data["target_inactivity_rate"],
    ]
    figure = go.Figure(
        go.Bar(
            x=values,
            y=labels,
            orientation="h",
            text=[f"{value:.2f}%" for value in values],
            textposition="outside",
            marker_color=["#90A4AE", LIGHT_GREEN, DARK_GREEN],
            hovertemplate=r"%{y}<br>%{x:.3f}%<extra></extra>",
        )
    )
    figure.update_layout(
        template="plotly_white",
        height=245,
        margin={"l": 10, "r": 35, "t": 8, "b": 10},
        showlegend=False,
        xaxis={
            "title": "Tiempo detenido (%)",
            "range": [0, max(values) * 1.25],
            "ticksuffix": "%",
        },
        yaxis={"autorange": "reversed"},
    )
    return figure


def _render_ctq_comparison(data: DmaicData) -> None:
    st.subheader("¿Qué tan cerca estamos de la meta?")
    chart_column, explanation_column = st.columns([1.5, 1], gap="large")
    with chart_column:
        st.plotly_chart(
            _ctq_figure(data),
            width="stretch",
            config={"displayModeBar": False},
        )
    with explanation_column:
        st.metric(
            "Brecha entre el piloto y la meta",
            f"{data['pilot_target_gap_pp']:.2f} p.p.",
            help=(
                "p.p. significa puntos porcentuales: es la resta entre la tasa "
                "del piloto y la meta."
            ),
        )
        st.write(
            "En el piloto, el equipo estuvo detenido más tiempo del que permite "
            "la meta. Las acciones propuestas todavía no se han probado."
        )
    st.caption(
        "El histórico resume un semestre y el piloto corresponde a septiembre. "
        "Son periodos distintos; la diferencia no demuestra por sí sola que el "
        "proceso haya mejorado o empeorado."
    )


def _render_measurement_system(data: DmaicData) -> None:
    measurement = data["measurement_system"]
    st.subheader("¿Podemos confiar en estas mediciones?")
    st.warning(
        "Dictamen actual: NO-GO. El método de medición necesita ajustes antes "
        "de usar estos datos para confirmar causas o demostrar una mejora."
    )
    grr_column, tolerance_column, categories_column = st.columns(3)
    with grr_column:
        st.metric(
            "Variación atribuida a la medición",
            f"{measurement['grr_percentage']:.2f}%",
            help="%GR&R. El criterio del estudio es estar por debajo de 10%.",
        )
    with tolerance_column:
        st.metric(
            "Rango de tolerancia consumido",
            f"{measurement['tolerance_percentage']:.2f}%",
            help="Más de 30% se considera inaceptable en el reporte.",
        )
    with categories_column:
        st.metric(
            "Niveles que puede distinguir",
            str(measurement["distinct_categories"]),
            help="El estudio pide distinguir al menos 5 niveles.",
        )
    st.caption(
        "Criterios del estudio: variación menor a 10%, error no mayor a 30% de "
        "la tolerancia y al menos 5 niveles distinguibles."
    )
    st.caption(
        "En promedio, los evaluadores difirieron "
        f"{measurement['operator_difference_minutes']:.2f} min al medir un paro. "
        "Hay que acordar cuándo empieza y termina una medición, usar el mismo "
        "instrumento y repetir la prueba."
    )
    with st.expander("¿Qué significan estas cifras?"):
        st.write(
            "%GR&R resume cuánto varía el resultado por el instrumento y por "
            "quién mide. El reporte encontró una diferencia estadísticamente "
            "significativa entre evaluadores "
            f"(p {measurement['operator_p_value_display']})."
        )
        st.write(
            "El NO-GO no significa que la página o el cálculo estén fallando: "
            "significa que primero se debe mejorar la forma de medir y repetir "
            "el estudio antes de avanzar al análisis."
        )


def _vsm_figure(data: ValueStreamData, future_state: bool) -> go.Figure:
    figure = go.Figure()
    box_width = 1.65
    step = 2.0
    y_bottom, y_top = 3.2, 5.5
    center_y = (y_bottom + y_top) / 2
    for index, stage in enumerate(data["stages"]):
        x_left = 0.2 + index * step
        x_right = x_left + box_width
        title = escape(stage["title"]).replace("\n", "<br>")
        detail = escape(stage["future" if future_state else "current"]).replace(
            "\n", "<br>"
        )
        figure.add_shape(
            type="rect",
            x0=x_left,
            x1=x_right,
            y0=y_bottom,
            y1=y_top,
            line={"color": GREEN, "width": 1.5},
            fillcolor="#E8F5E9" if future_state else PALE_GREEN,
        )
        figure.add_annotation(
            x=(x_left + x_right) / 2,
            y=center_y,
            text=f"<b>{index + 1}. {title}</b><br><br>{detail}",
            showarrow=False,
            align="center",
            font={"size": 10, "color": DARK_GREEN},
        )
        if index < len(data["stages"]) - 1:
            next_left = 0.2 + (index + 1) * step
            figure.add_annotation(
                x=next_left,
                y=center_y,
                ax=x_right,
                ay=center_y,
                xref="x",
                yref="y",
                axref="x",
                ayref="y",
                text="",
                showarrow=True,
                arrowhead=2,
                arrowwidth=1.5,
                arrowcolor=GREEN,
            )

    top_note = (
        "Futuro propuesto; no se asignan tiempos ni ahorros sin una medición piloto."
        if future_state
        else "Cola reportada: 24–48 h · Setup total en etapas 2–4: 10 min, sin desglose."
    )
    figure.add_annotation(
        x=6.9,
        y=7.1,
        text=f"<b>{top_note}</b>",
        showarrow=False,
        font={"size": 12, "color": DARK_GREEN},
    )
    figure.add_annotation(
        x=6.9,
        y=1.45,
        text="Inventario/WIP y flujo de información: por medir o documentar.",
        showarrow=False,
        font={"size": 11, "color": GREEN},
    )
    figure.update_layout(
        template="plotly_white",
        height=390,
        margin={"l": 8, "r": 8, "t": 12, "b": 8},
        showlegend=False,
        xaxis={"range": [0, 14.2], "visible": False, "fixedrange": True},
        yaxis={"range": [0.8, 7.8], "visible": False, "fixedrange": True},
    )
    return figure


def _format_percent_range(bounds: tuple[float, float]) -> str:
    return f"{bounds[0]:.2f}–{bounds[1]:.2f}%"


def _render_vsm(data: ValueStreamData) -> None:
    with st.expander("Mapa del flujo de trabajo (VSM) · Actual y propuesto", expanded=False):
        st.caption(data["source_note"])
        st.caption(
            "El mapa muestra las etapas del proceso y dónde se acumula espera. "
            "PCE es la proporción del tiempo que agrega valor al tiempo total."
        )
        view = st.radio(
            "Vista del mapa",
            ("Estado actual reportado", "Estado futuro propuesto"),
            horizontal=True,
        )
        if view == "Estado actual reportado":
            activity, queue, pce = st.columns(3)
            with activity:
                st.metric(
                    "Tiempo reportado en reserva, preparación y ejecución",
                    f"{data['reported_value_added_minutes']:.0f} min",
                    delta="2 reserva + 10 preparación + 60 fabricación",
                    delta_color="off",
                )
            with queue:
                st.metric(
                    "Espera en cola reportada",
                    f"{data['queue_wait_hours'][0]}–{data['queue_wait_hours'][1]} h",
                    delta="Base de medición por cotejar",
                    delta_color="off",
                )
            with pce:
                st.metric(
                    "Eficiencia de flujo provisional (PCE)",
                    _format_percent_range(data["provisional_pce_bounds"]),
                    delta="Solo se cuentan 60 min de fabricación",
                    delta_color="off",
                )
            st.plotly_chart(
                _vsm_figure(data, future_state=False),
                width="stretch",
                config={"displayModeBar": False},
            )
            with st.container(border=True):
                st.markdown("#### Revisión del cálculo PCE")
                st.write(
                    "El documento original suma reserva (2 min), preparación "
                    "(10 min) y fabricación (60 min) como tiempo que agrega valor, "
                    "aunque esa clasificación aún no está confirmada. Con los 72 "
                    "min reportados, la eficiencia de flujo queda en "
                    f"{_format_percent_range(data['reported_pce_bounds'])}. "
                    "Si contamos solo los 60 min de fabricación como valor "
                    "agregado y dejamos reserva, preparación y espera fuera de "
                    "ese tiempo, el cálculo provisional es "
                    f"{_format_percent_range(data['provisional_pce_bounds'])}. "
                    "Ambos resultados son menores a 5%; falta confirmar los "
                    "tiempos y la clasificación con la fuente original."
                )
        else:
            st.caption(
                "Este es un plan, no un resultado implementado. Muestra acciones "
                "propuestas para atender riesgos prioritarios; su efecto se medirá "
                "después de una prueba piloto."
            )
            st.metric("PCE futuro", "Por medir")
            st.plotly_chart(
                _vsm_figure(data, future_state=True),
                width="stretch",
                config={"displayModeBar": False},
            )


def _render_risks(data: DmaicData) -> None:
    risks = top_amef_risks(data["amef"], limit=3)
    st.subheader("Tres riesgos con mayor prioridad")
    st.caption(
        "NPR es un puntaje para ordenar riesgos según su severidad, frecuencia "
        "y posibilidad de detectarlos. Un puntaje mayor merece atención primero."
    )
    if risks.empty:
        st.info("No hay riesgos completos para mostrar.")
        return
    for column, (_, risk) in zip(st.columns(len(risks)), risks.iterrows()):
        with column:
            with st.container(border=True):
                st.metric("Puntaje de prioridad (NPR)", f"{risk['NPR inicial']:,.0f}")
                for field in ("Descripción", "Modo de falla", "Causa"):
                    st.markdown(f"**{field}**")
                    st.write(risk[field])


def _render_solutions_and_control() -> None:
    st.subheader("Acciones recomendadas a partir del análisis de fallas (AMEF)")
    st.caption(
        "Son propuestas, no acciones implementadas. El Nivel Sigma 4.0 es una "
        "meta proyectada, no un resultado medido. Primero se debe validar el "
        "método de medición."
    )
    st.subheader("Referencia y meta proyectadas")
    st.caption(
        "DPMO significa defectos por millón de oportunidades. El Nivel Sigma y "
        "el DPMO resumen el desempeño; aquí los valores futuros son estimaciones."
    )
    before, after = st.columns(2)
    with before:
        with st.container(border=True):
            st.markdown("#### Situación histórica")
            st.metric(
                "Nivel Sigma de referencia",
                "2.21",
                help="Indicador resumido de qué tan seguido ocurre un defecto; más alto es mejor.",
            )
            st.metric(
                "DPMO de referencia",
                "237,500",
                help="Defectos por millón de oportunidades.",
            )
    with after:
        with st.container(border=True):
            st.markdown("#### Meta del proyecto")
            st.metric(
                "Nivel Sigma proyectado",
                "4.0",
                help="Meta estimada, todavía no comprobada en una prueba.",
            )
            st.metric(
                "DPMO proyectado",
                "6,210",
                help="Estimación; debe comprobarse después de implementar las acciones.",
            )

    st.subheader("Acciones propuestas")
    for column, (heading, description) in zip(
        st.columns(3),
        (
            (
                "Evitar reservas excesivas",
                "Agregar al sistema web un límite de tiempo para que una sola persona "
                "no ocupe la agenda de forma continua (Poka-Yoke).",
            ),
            (
                "Revisar el material de impresión 3D",
                "Pesar el carrete antes de imprimir y compararlo con la cantidad "
                "necesaria para reducir el riesgo de quedarse sin filamento.",
            ),
            (
                "Simular el programa CNC antes de fabricar",
                "Revisar el programa de la fresadora en una herramienta de "
                "simulación (CAM) y detenerlo si muestra una colisión.",
            ),
        ),
    ):
        with column:
            with st.expander(heading, expanded=True):
                st.write(description)

    with st.container(border=True):
        st.markdown("#### Plan de control propuesto")
        st.markdown(
            "- Auditorías semanales 5S y revisión mensual del log web: frecuencias "
            "propuestas, pendientes de validación.\n"
            "- Frecuencia definitiva, umbrales de intervención, responsables y "
            "evidencias: por definir."
        )


dashboard_data = load_dmaic_data()
with st.sidebar:
    st.title("Six Sigma")
    st.caption("DMAIC: Definir, Medir, Analizar, Mejorar y Controlar")
    if st.button("Volver a la página inicial", width="stretch"):
        st.switch_page("app.py")
    group_by = st.selectbox("Agrupar gráficos por", ("Tipo Equipo", "Equipo Reservado"))
    st.divider()
    st.caption(
        f"Resumen anónimo con datos agregados · corte "
        f"{dashboard_data['updated_at']}. No muestra registros individuales."
    )

st.title("Proyecto Six Sigma (DMAIC)")
st.caption(
    "Disponibilidad de la celda de manufactura · Resultados medidos y acciones "
    "propuestas, explicados en lenguaje directo"
)
analysis_tab, control_tab = st.tabs(
    ["Datos y análisis", "Acciones propuestas y control"]
)

with analysis_tab:
    _render_operational_kpis(dashboard_data)
    _render_ctq_comparison(dashboard_data)
    _render_measurement_system(dashboard_data)
    with st.expander("Carta del proyecto · Problema, objetivo y alcance"):
        _render_charter_summary(dashboard_data)
    pareto_column, time_column = st.columns(2, gap="large")
    with pareto_column:
        st.subheader("¿Qué equipos acumulan más tiempo detenido?")
        st.caption(
            "Las barras se ordenan de mayor a menor; la línea muestra qué parte "
            "del tiempo detenido total se acumula."
        )
        st.plotly_chart(
            _pareto_figure(dashboard_data, group_by),
            width="stretch",
            config={"displayModeBar": False},
        )
    with time_column:
        st.subheader("Minutos en operación y detenidos")
        st.caption("Compara los minutos de uso y de inactividad en cada grupo.")
        st.plotly_chart(
            _time_figure(dashboard_data, group_by),
            width="stretch",
            config={"displayModeBar": False},
        )
    _render_risks(dashboard_data)
    _render_vsm(dashboard_data["value_stream_map"])

with control_tab:
    _render_solutions_and_control()
