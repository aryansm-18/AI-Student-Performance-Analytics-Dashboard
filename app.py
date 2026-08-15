import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import seaborn as sns
import matplotlib.pyplot as plt

from io import BytesIO

from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer
)

from reportlab.lib.styles import getSampleStyleSheet


from model import (
    predict_student,
    run_models,
    get_dataset_info
)

# PDF

def create_pdf(score, performance, status):

    buffer = BytesIO()

    doc = SimpleDocTemplate(buffer)

    styles = getSampleStyleSheet()

    data = []

    data.append(
        Paragraph(
            "Student Performance Report",
            styles["Title"]
        )
    )

    data.append(Spacer(1,12))


    data.append(
        Paragraph(
            f"Predicted Marks : {score:.2f}/20",
            styles["Normal"]
        )
    )


    data.append(
        Paragraph(
            f"Performance : {performance}",
            styles["Normal"]
        )
    )


    data.append(
        Paragraph(
            f"Status : {status}",
            styles["Normal"]
        )
    )

    doc.build(data)

    buffer.seek(0)

    return buffer

# PAGE

st.set_page_config(
    page_title="Student AI Dashboard",
    page_icon="🎓",
    layout="wide"
)

st.title(
"🎓 AI Student Performance Prediction"
)

st.write(
"Machine Learning based academic prediction system"
)

# INPUT

st.sidebar.header(
"Student Input"
)

G1 = st.sidebar.slider(
"1st Semester Score",
0,50,0
)

G2 = st.sidebar.slider(
"2nd Semester Score",
0,50,0
)

studytime = st.sidebar.slider(
"Study Time",
0,12,0
)

failures = st.sidebar.slider(
"Past Failures",
0,10,0
)

absences = st.sidebar.slider(
"Absences",
0,50,0
)

traveltime = st.sidebar.slider(
"Travel Time",
0,12,0
)

freetime = st.sidebar.slider(
"Free Time",
0,10,0
)

goout = st.sidebar.slider(
"Going Out",
0,10,0
)

health = st.sidebar.slider(
"Health",
0,10,0
)

input_data = [

G1,
G2,
studytime,
failures,
absences,
traveltime,
freetime,
goout,
health

]

# PREDICTION

if st.sidebar.button(
"Predict Result"
):

    score = predict_student(
        input_data
    )

    metrics, importance = run_models(
        input_data
    )

    score = max(
        0,
        min(score,20)
    )

    # performance

    if score >=15:

        performance="Excellent"

    elif score>=10:

        performance="Good"

    elif score>=5:

        performance="Average"

    else:

        performance="At Risk"

    if score>=10:

        status="PASS"

    else:

        status="FAIL"

    # save values

    st.session_state.score = score

    st.session_state.performance = performance

    st.session_state.status = status

    st.session_state.metrics = metrics

    st.session_state.importance = importance

# DISPLAY

if "score" in st.session_state:

    score = st.session_state.score

    performance = st.session_state.performance

    status = st.session_state.status

    metrics = st.session_state.metrics

    importance = st.session_state.importance

    # CARDS

    c1,c2,c3 = st.columns(3)

    c1.metric(
    "Predicted Score",
    f"{score:.2f}/20"
    )

    c2.metric(
    "Performance",
    performance
    )

    c3.metric(
    "Status",
    status
    )

    # GAUGE

    st.subheader(
    "Performance Gauge"
    )

    fig = go.Figure(
    go.Indicator(

        mode="gauge+number",

        value=score,

        gauge={

            "axis":{
            "range":[0,20]
            },

            "bar":{
            "color":"white"
            },

            "steps":[

            {
            "range":[0,5],
            "color":"red"
            },

            {
            "range":[5,15],
            "color":"yellow"
            },

            {
            "range":[15,20],
            "color":"green"
            }

            ]

        }

    )
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    # PDF

    pdf = create_pdf(
        score,
        performance,
        status
    )

    st.download_button(
        "Download PDF",
        pdf,
        file_name="Student_Report.pdf"
    )

    # DATASET

    st.header(
    "Dataset Information"
    )

    info = get_dataset_info()

    a,b,c = st.columns(3)

    a.metric(
    "Records",
    info["Records"]
    )

    b.metric(
    "Features",
    info["Features"]
    )

    c.metric(
    "Split",
    info["Train/Test Split"]
    )

    # RECOMMENDATION

    st.header(
    "Recommendations"
    )

    if studytime <3:

        st.write(
        "• Increase study hours"
        )

    if absences >10:

        st.write(
        "• Reduce absences"
        )

    if failures>0:

        st.write(
        "• Focus on weak subjects"
        )

    if goout>5:

        st.write(
        "• Balance social activities"
        )

    if health<5:

        st.write(
        "• Improve health routine"
        )

    # TABS

    tab1,tab2,tab3 = st.tabs(
    [
    "Model Metrics",
    "Feature Importance",
    "Confusion Matrix"
    ]
    )

    # MODEL TAB

    with tab1:

        df = pd.DataFrame({

        "Model":list(metrics.keys()),

        "Accuracy":[
        metrics[x]["Accuracy"]
        for x in metrics
        ]

        })

        df["Accuracy"] = df["Accuracy"].astype(float)

        chart = px.bar(
            df,
            x="Model",
            y="Accuracy",
            text="Accuracy",
            template="plotly_dark"
        )

        chart.update_traces(
        texttemplate="%{text:.3f}"
        )

        st.plotly_chart(
        chart,
        use_container_width=True
        )

        st.dataframe(
            df.style.format(
            {
            "Accuracy":"{:.3f}"
            }
            )
        )

    # FEATURE IMPORTANCE

    with tab2:

        st.write(
        "Feature impact on prediction"
        )

        st.bar_chart(
            importance.set_index("Feature")
        )

    # CONFUSION

    with tab3:

        cm = metrics["Random Forest"]["Confusion Matrix"]

        fig,ax = plt.subplots()

        sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="viridis",
        ax=ax
        )

        st.pyplot(fig)

else:

    st.info(
    "Enter student details and click Predict Result"
    )

st.markdown("---")

st.caption(
"Developed using Streamlit, Scikit Learn and Machine Learning"
)

st.caption(
"Made by Aryan Mehta"
)