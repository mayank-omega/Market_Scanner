import streamlit as st

st.set_page_config(
    page_title="Swing Scanner",
    page_icon="SS",
    layout="wide",
    initial_sidebar_state="expanded",
)

from ui.styles import inject_css
from ui.sidebar import render_sidebar
from pages.scan_page import render_scan
from pages.predict_page import render_predict
from pages.performance_page import render_performance

inject_css()

if "page" not in st.session_state:
    st.session_state.page = "Scan"
if "selected_stock" not in st.session_state:
    st.session_state.selected_stock = "RELIANCE"

page = render_sidebar()

if page == "Scan":
    render_scan()
elif page == "Predict":
    render_predict()
elif page == "Performance":
    render_performance()
