"""ui/styles.py"""
import streamlit as st

def inject_css():
    st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Bebas+Neue&family=Share+Tech+Mono&family=Inter:wght@300;400;500;600&display=swap');

:root{
  --bg:#f0f6ff; --bg1:#e4eeff; --bg2:#ffffff; --bg3:#f7faff; --bg4:#eaf2ff;
  --b0:#c8dcf5; --b1:#b0caea; --b2:#7aaad8; --b3:#4a88c8;
  --sky:#1a6fc4; --sky2:#0d5aaa; --skyfx:rgba(26,111,196,.10);
  --green:#0a9e6e; --greenfx:rgba(10,158,110,.10);
  --red:#d42b4f;  --redfx:rgba(212,43,79,.09);
  --cyan:#0891b2; --amber:#d97706; --gold:#b45309;
  --t0:#0a1628; --t1:#1e3a5f; --t2:#4a6a90; --t3:#8aaccf;
  --mono:'Share Tech Mono',monospace;
  --head:'Bebas Neue',sans-serif;
  --body:'Inter',sans-serif;
}

*,*::before,*::after{box-sizing:border-box;}

html,body,[class*="css"]{
  background:var(--bg)!important;
  color:var(--t0)!important;
  font-family:var(--body)!important;
}

.stApp{
  background:var(--bg)!important;
  background-image:
    radial-gradient(ellipse 80% 40% at 0% 0%, rgba(26,111,196,.07) 0%,transparent 60%),
    radial-gradient(ellipse 60% 50% at 100% 100%, rgba(8,145,178,.05) 0%,transparent 60%)!important;
}

/* Hide chrome */
#MainMenu,footer,header,[data-testid="stHeader"],[data-testid="stToolbar"],.stDeployButton{display:none!important;}
.main .block-container{padding:0 2rem 3rem 2rem!important;max-width:100%!important;}

/* SIDEBAR */
section[data-testid="stSidebar"]{
  background:var(--bg1)!important;
  border-right:2px solid var(--b0)!important;
}
section[data-testid="stSidebar"]>div{background:transparent!important;padding:0!important;}
/* NOTE: do NOT hide sidebar buttons - they are the nav */

/* Nav buttons inside sidebar - style them as menu items */
section[data-testid="stSidebar"] .stButton>button{
  background:transparent!important;
  border:none!important;
  color:transparent!important;
  font-size:0!important;
  padding:0!important;
  height:0!important;
  overflow:hidden!important;
  position:absolute!important;
  width:100%!important;
  top:0!important;
  left:0!important;
  cursor:pointer!important;
  opacity:0!important;
}
section[data-testid="stSidebar"] .stButton{position:relative!important;}

/* TABS */
.stTabs [data-baseweb="tab-list"]{
  background:var(--bg2)!important;
  border-bottom:2px solid var(--b0)!important;
  gap:0!important; padding:0!important;
  box-shadow:0 2px 8px rgba(26,111,196,.06)!important;
}
.stTabs [data-baseweb="tab"]{
  background:transparent!important;
  color:var(--t2)!important;
  font-family:var(--mono)!important;
  font-size:.7rem!important;
  letter-spacing:.16em!important;
  text-transform:uppercase!important;
  padding:1rem 2.2rem!important;
  border:none!important;
  border-bottom:3px solid transparent!important;
  transition:all .2s!important;
}
.stTabs [data-baseweb="tab"]:hover{
  color:var(--sky)!important;
  background:var(--skyfx)!important;
}
.stTabs [aria-selected="true"]{
  color:var(--sky)!important;
  border-bottom-color:var(--sky)!important;
  background:var(--skyfx)!important;
  font-weight:500!important;
}
[data-testid="stTabsContent"]{padding-top:1.5rem!important;}

/* MAIN BUTTONS */
.stButton>button{
  background:var(--sky)!important;
  border:none!important;
  color:#fff!important;
  font-family:var(--mono)!important;
  font-size:.68rem!important;
  letter-spacing:.16em!important;
  text-transform:uppercase!important;
  padding:.6rem 1.6rem!important;
  border-radius:4px!important;
  transition:all .15s!important;
  box-shadow:0 2px 8px rgba(26,111,196,.25)!important;
}
.stButton>button:hover{
  background:var(--sky2)!important;
  box-shadow:0 4px 16px rgba(26,111,196,.35)!important;
  transform:translateY(-1px)!important;
}
.stButton>button:active{transform:translateY(0)!important;}

/* SELECTBOX */
.stSelectbox>div>div{
  background:var(--bg2)!important;
  border:1.5px solid var(--b1)!important;
  border-radius:6px!important;
  color:var(--t0)!important;
  font-family:var(--body)!important;
  font-size:.85rem!important;
  box-shadow:0 1px 4px rgba(26,111,196,.08)!important;
}
.stSelectbox>div>div:focus-within{border-color:var(--sky)!important;}
.stSelectbox label{
  color:var(--t2)!important;
  font-family:var(--mono)!important;
  font-size:.56rem!important;
  letter-spacing:.2em!important;
  text-transform:uppercase!important;
}

/* METRICS */
[data-testid="metric-container"]{
  background:var(--bg2)!important;
  border:1.5px solid var(--b0)!important;
  border-top:3px solid var(--sky)!important;
  border-radius:8px!important;
  padding:1rem 1.2rem!important;
  box-shadow:0 2px 12px rgba(26,111,196,.07)!important;
}
[data-testid="metric-container"] label{
  color:var(--t2)!important;
  font-family:var(--mono)!important;
  font-size:.56rem!important;
  letter-spacing:.2em!important;
  text-transform:uppercase!important;
}
[data-testid="metric-container"] [data-testid="stMetricValue"]{
  color:var(--t0)!important;
  font-family:var(--mono)!important;
  font-size:1.4rem!important;
  font-weight:400!important;
}
[data-testid="stMetricDelta"]{font-family:var(--mono)!important;font-size:.62rem!important;}

/* SPINNER */
.stSpinner>div{border-top-color:var(--sky)!important;}

/* SCROLLBAR */
::-webkit-scrollbar{width:5px;height:5px;}
::-webkit-scrollbar-track{background:var(--bg);}
::-webkit-scrollbar-thumb{background:var(--b2);border-radius:3px;}
::-webkit-scrollbar-thumb:hover{background:var(--sky);}

hr{border-color:var(--b0)!important;}

/* ── DESIGN SYSTEM COMPONENTS ── */
.page-title{
  font-family:var(--head)!important;
  font-size:3rem!important;
  letter-spacing:.06em!important;
  color:var(--t0)!important;
  line-height:1!important;
}
.page-sub{
  font-family:var(--mono)!important;
  font-size:.56rem!important;
  letter-spacing:.26em!important;
  color:var(--t3)!important;
  text-transform:uppercase!important;
  margin-top:4px!important;
}
.sky-rule{
  height:2px;
  background:linear-gradient(90deg,var(--sky),rgba(26,111,196,.15) 60%,transparent);
  margin:1rem 0 1.6rem;
  border-radius:1px;
}
.dim-rule{
  height:1px;
  background:linear-gradient(90deg,transparent,var(--b0),transparent);
  margin:1.6rem 0;
}
.section-lbl{
  font-family:var(--mono);
  font-size:.56rem;
  letter-spacing:.28em;
  text-transform:uppercase;
  color:var(--t2);
  padding-bottom:.5rem;
  border-bottom:1.5px solid var(--b0);
  margin-bottom:1.2rem;
}
.card{
  background:var(--bg2);
  border:1.5px solid var(--b0);
  border-radius:8px;
  padding:1.4rem 1.6rem;
  box-shadow:0 2px 12px rgba(26,111,196,.06);
}
.card-top-sky{border-top:3px solid var(--sky)!important;}
.card-top-green{border-top:3px solid var(--green)!important;}
.card-top-red{border-top:3px solid var(--red)!important;}
.kpi{
  background:var(--bg2);
  border:1.5px solid var(--b0);
  border-top:3px solid var(--sky);
  border-radius:8px;
  padding:1rem 1.1rem;
  text-align:center;
  box-shadow:0 2px 10px rgba(26,111,196,.07);
}
.kl{font-family:var(--mono);font-size:.52rem;letter-spacing:.22em;text-transform:uppercase;color:var(--t2);}
.kv{font-family:var(--mono);font-size:1.5rem;color:var(--t0);margin-top:4px;line-height:1;}
.kv.g{color:var(--green);}
.kv.r{color:var(--red);}
.kv.b{color:var(--sky);}
.kv.cy{color:var(--cyan);}
.kv.am{color:var(--amber);}
.lbl{font-family:var(--mono);font-size:.54rem;letter-spacing:.18em;text-transform:uppercase;color:var(--t2);}
.val{font-family:var(--mono);font-size:1rem;color:var(--t0);margin-top:3px;}
.val.g{color:var(--green);} .val.r{color:var(--red);} .val.b{color:var(--sky);} .val.cy{color:var(--cyan);}

/* Signal tags */
.tag-b{background:rgba(10,158,110,.10);border:1.5px solid rgba(10,158,110,.4);color:var(--green);font-family:var(--mono);font-size:.58rem;letter-spacing:.1em;padding:3px 10px;display:inline-block;border-radius:4px;font-weight:500;}
.tag-s{background:rgba(212,43,79,.10);border:1.5px solid rgba(212,43,79,.4);color:var(--red);font-family:var(--mono);font-size:.58rem;letter-spacing:.1em;padding:3px 10px;display:inline-block;border-radius:4px;font-weight:500;}
.tag-n{background:rgba(217,119,6,.10);border:1.5px solid rgba(217,119,6,.4);color:var(--amber);font-family:var(--mono);font-size:.58rem;letter-spacing:.1em;padding:3px 10px;display:inline-block;border-radius:4px;font-weight:500;}

/* Animated live dot */
.dot-on{display:inline-block;width:7px;height:7px;border-radius:50%;background:var(--green);box-shadow:0 0 8px var(--green);animation:blink 2s infinite;}
.dot-off{display:inline-block;width:7px;height:7px;border-radius:50%;background:var(--red);}
@keyframes blink{0%,100%{opacity:1;}50%{opacity:.3;}}

/* Progress bars */
.pbar{height:6px;background:var(--bg4);overflow:hidden;margin:4px 0;border-radius:3px;}
.pbar-b{height:100%;background:linear-gradient(90deg,rgba(10,158,110,.4),var(--green));border-radius:3px;}
.pbar-s{height:100%;background:linear-gradient(90deg,rgba(212,43,79,.4),var(--red));border-radius:3px;}
.pbar-sky{height:100%;background:linear-gradient(90deg,rgba(26,111,196,.3),var(--sky));border-radius:3px;}

/* Risk segments */
.risk-seg{display:inline-block;width:11px;height:11px;border-radius:2px;margin:0 1px;}

/* API status banner */
.api-live{background:rgba(10,158,110,.08);border:1.5px solid rgba(10,158,110,.3);border-radius:6px;padding:.5rem .9rem;display:inline-flex;align-items:center;gap:7px;}
.api-dead{background:rgba(212,43,79,.08);border:1.5px solid rgba(212,43,79,.3);border-radius:6px;padding:.5rem .9rem;display:inline-flex;align-items:center;gap:7px;}

/* Table styles */
.ss-table{width:100%;border-collapse:collapse;font-family:var(--mono);}
.ss-table thead tr{background:var(--bg1);}
.ss-table th{padding:.6rem .9rem;text-align:left;font-size:.52rem;letter-spacing:.2em;color:var(--t2);font-weight:400;border-bottom:2px solid var(--b0);white-space:nowrap;}
.ss-table td{padding:.72rem .9rem;border-bottom:1px solid var(--bg4);font-size:.82rem;color:var(--t1);}
.ss-table tr:hover td{background:var(--bg3);}

/* Sidebar nav item */
.nav-item{
  display:block;width:100%;padding:.85rem 1.4rem;
  border-left:3px solid transparent;
  cursor:pointer;transition:all .15s;
  text-align:left;
}
.nav-item:hover{background:var(--skyfx);border-left-color:var(--b2);}
.nav-item.active{background:var(--skyfx);border-left-color:var(--sky);}
.nav-num{font-family:var(--mono);font-size:.56rem;color:var(--t3);}
.nav-label{font-family:var(--mono);font-size:.72rem;letter-spacing:.1em;color:var(--t1);}
.nav-label.active{color:var(--sky);}
.nav-desc{font-family:var(--mono);font-size:.5rem;color:var(--t3);margin-top:1px;}
</style>
""", unsafe_allow_html=True)
