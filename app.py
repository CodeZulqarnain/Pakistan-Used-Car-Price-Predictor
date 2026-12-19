"""
Pakistan Used Car Price Predictor
Multiple Linear Regression (OLS) with one-hot encoded car model.
Developed by CodeZulqarnain · https://github.com/CodeZulqarnain
"""
import json
import joblib
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

# ----------------------------------------------------------------- config
st.set_page_config(
    page_title="Pakistan Used Car Price Predictor · CodeZulqarnain",
    page_icon="🚗",
    layout="wide",
    initial_sidebar_state="collapsed",
)

AUTHOR = "ZULQARNAIN MOHI UD DIN | CodeZulqarnain"
AUTHOR_URL = "https://github.com/CodeZulqarnain"
REPO_URL = "https://github.com/CodeZulqarnain/Pakistan-Used-Car-Price-Predictor"
REF_YEAR = 2020          # in the dataset: Age = 2020 - Year
TEST_MAE = 1.24          # test-set MAE in lakh (from the lab)
CARS = {
    "Alto": "Suzuki Alto",
    "Mehran VXR": "Suzuki Mehran VXR",
    "Cultus VXR": "Suzuki Cultus VXR",
    "City IVTEC": "Honda City IVTEC",
    "Civic": "Honda Civic VTi Oriel",
    "Corolla GLI": "Toyota Corolla GLI",
}


@st.cache_resource
def load_model():
    return joblib.load("car_price_model.joblib"), joblib.load("columns.joblib")


model, COLS = load_model()
COEF = dict(zip(COLS, model.coef_))


def make_rows(models, years, km, fuel):
    """Build the model input for lists of cars / years (same encoding as training)."""
    n = max(len(models), len(years))
    models = models * n if len(models) == 1 else models
    years = years * n if len(years) == 1 else years
    df = pd.DataFrame({
        "Age": [REF_YEAR - y for y in years],
        "KM_k": [km / 1000] * n,
        "CNG": [int(fuel == "CNG")] * n,
        "Model": models,
    })
    df = pd.get_dummies(df, columns=["Model"], dtype=int)
    return df.reindex(columns=COLS, fill_value=0)


def embed(html, height):
    """Render an HTML block (st.iframe on new Streamlit, components.html on older)."""
    if hasattr(st, "iframe"):
        st.iframe(html, height=height)
    else:
        components.html(html, height=height)


def predict(models, years, km, fuel):
    p = model.predict(make_rows(models, years, km, fuel))
    return [round(max(float(v), 0.5), 2) for v in p]


# ------------------------------------------------------------------ styling
st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"], .stApp { font-family: 'Inter', sans-serif; }
#MainMenu, footer, header[data-testid="stHeader"] { visibility: hidden; height: 0; }
.block-container { padding-top: 1.2rem; padding-bottom: 1rem; max-width: 1180px; }

/* animated background */
.stApp {
  background: linear-gradient(125deg, #070b14, #0b1d3a, #0a2a43, #0b1220);
  background-size: 400% 400%;
  animation: bgshift 18s ease infinite;
}
@keyframes bgshift { 0%{background-position:0% 50%} 50%{background-position:100% 50%} 100%{background-position:0% 50%} }
.blob { position: fixed; border-radius: 50%; filter: blur(80px); opacity: .28; z-index: 0; pointer-events: none; }
.b1 { width: 380px; height: 380px; background:#0ea5e9; top:-90px; left:-90px; animation: float1 14s ease-in-out infinite; }
.b2 { width: 320px; height: 320px; background:#8b5cf6; bottom:-80px; right:-60px; animation: float2 17s ease-in-out infinite; }
.b3 { width: 240px; height: 240px; background:#10b981; top:45%; left:55%; opacity:.14; animation: float1 20s ease-in-out infinite reverse; }
@keyframes float1 { 0%,100%{transform:translate(0,0)} 50%{transform:translate(60px,50px)} }
@keyframes float2 { 0%,100%{transform:translate(0,0)} 50%{transform:translate(-70px,-40px)} }

/* hero */
.hero { text-align:center; padding: 26px 10px 8px; position: relative; z-index: 1; animation: rise .9s ease both; }
.hero .tag { display:inline-block; font-size:.78rem; letter-spacing:.14em; text-transform:uppercase; color:#7dd3fc;
  border:1px solid rgba(125,211,252,.35); padding:5px 14px; border-radius:999px; background:rgba(14,165,233,.08); }
.hero h1 { font-size: clamp(2rem, 5vw, 3.4rem); font-weight: 800; margin: 14px 0 6px; line-height:1.1;
  background: linear-gradient(90deg,#ffffff,#7dd3fc,#a78bfa,#ffffff); background-size: 300% 100%;
  -webkit-background-clip: text; background-clip: text; color: transparent; animation: shine 7s linear infinite; }
@keyframes shine { 0%{background-position:0% 0} 100%{background-position:300% 0} }
.hero p { color:#9fb3c8; font-size:1.05rem; margin: 0 auto; max-width: 640px; }
.chips { display:flex; flex-wrap:wrap; justify-content:center; gap:10px; margin-top:18px; }
.chip { background:rgba(255,255,255,.06); border:1px solid rgba(255,255,255,.12); padding:7px 14px; border-radius:999px;
  font-size:.85rem; color:#dbeafe; backdrop-filter: blur(6px); transition: transform .25s, background .25s; }
.chip:hover { transform: translateY(-3px); background: rgba(56,189,248,.18); }
.chip b { color:#fff; }
@keyframes rise { from{opacity:0; transform:translateY(24px)} to{opacity:1; transform:none} }

/* glass cards (st.container(border=True)) */
div[data-testid="stVerticalBlockBorderWrapper"] {
  background: rgba(255,255,255,.045); border: 1px solid rgba(255,255,255,.12) !important; border-radius: 20px;
  backdrop-filter: blur(12px); box-shadow: 0 10px 40px rgba(0,0,0,.35); animation: rise .9s ease both; position: relative; z-index:1;
}
.sec { font-size:.8rem; letter-spacing:.14em; text-transform:uppercase; color:#7dd3fc; margin: 4px 0 10px; font-weight:600; }

/* widgets */
label, .stSelectbox label, .stSlider label, .stRadio label { color:#cbd5e1 !important; font-weight:600 !important; }
div[data-baseweb="select"] > div { background: rgba(255,255,255,.07) !important; border-radius: 12px !important; border:1px solid rgba(255,255,255,.14) !important; }
div[role="radiogroup"] label { background: rgba(255,255,255,.06); border:1px solid rgba(255,255,255,.14); padding:6px 16px; border-radius:12px; margin-right:8px; transition: all .2s; }
div[role="radiogroup"] label:hover { border-color:#38bdf8; transform: translateY(-2px); }

/* dark select / slider / expander fixes */
div[data-baseweb="select"] * { color:#e5e7eb !important; }
div[data-baseweb="popover"] ul, div[data-baseweb="popover"] li, div[data-baseweb="menu"] { background:#111a2e !important; color:#e5e7eb !important; }
div[data-baseweb="popover"] li:hover { background:rgba(56,189,248,.2) !important; }
div[data-testid="stSlider"] [role="slider"] { background:#38bdf8 !important; box-shadow:0 0 0 5px rgba(56,189,248,.25) !important; }
div[data-testid="stSlider"] [data-testid="stSliderThumbValue"] { color:#7dd3fc !important; font-weight:700; }
div[data-testid="stSlider"] [data-baseweb="slider"] > div > div { background: linear-gradient(90deg,#0ea5e9,#8b5cf6) !important; }
div[data-testid="stSlider"] [data-baseweb="slider"] > div > div > div { background: rgba(255,255,255,.12) !important; }
div[role="radiogroup"] label p { color:#e5e7eb !important; }
div[data-testid="stExpander"] { background: rgba(255,255,255,.045); border:1px solid rgba(255,255,255,.12) !important; border-radius:16px; position:relative; z-index:1; }
div[data-testid="stExpander"] summary, div[data-testid="stExpander"] summary * { color:#e5e7eb !important; font-weight:600; }
div[data-testid="stMetric"] { background: rgba(255,255,255,.05); border:1px solid rgba(255,255,255,.1); border-radius:14px; padding:12px 14px; }
div[data-testid="stMetricValue"] { color:#7dd3fc; font-weight:800; }

/* footer */
.footer { font-family:'Inter',sans-serif; text-align:center; margin: 22px 0 6px; color:#94a3b8; font-size:.92rem; position:relative; z-index:1; }
.footer a { color:#7dd3fc; text-decoration:none; font-weight:700; }
.dev { display:inline-block; margin-top:10px; padding:10px 22px; border-radius:999px; font-weight:700; color:#fff !important;
  background: linear-gradient(90deg,#0ea5e9,#8b5cf6,#10b981,#0ea5e9); background-size:300% 100%; animation: shine2 6s linear infinite;
  box-shadow: 0 0 24px rgba(56,189,248,.45); text-decoration:none; transition: transform .25s; }
.dev:hover { transform: scale(1.06); }
@keyframes shine2 { 0%{background-position:0% 0} 100%{background-position:300% 0} }
.heart { display:inline-block; animation: beat 1.2s infinite; color:#fb7185; }
@keyframes beat { 0%,100%{transform:scale(1)} 50%{transform:scale(1.3)} }
.note { color:#7b8ba1; font-size:.8rem; max-width: 820px; margin: 10px auto 0; }
</style>
<div class="blob b1"></div><div class="blob b2"></div><div class="blob b3"></div>
""",
    unsafe_allow_html=True,
)

# --------------------------------------------------------------------- hero
st.markdown(
    f"""
<div class="hero">
  <span class="tag">Machine Learning · Multiple Linear Regression</span>
  <h1>Pakistan Used Car Price Predictor</h1>
  <p>Get an instant, explainable price estimate for six of Pakistan's most popular used cars.</p>
  <div class="chips">
    <span class="chip">🎯 Test R² <b>0.90</b></span>
    <span class="chip">📏 Avg. error <b>±{TEST_MAE} lakh</b></span>
    <span class="chip">🗃️ <b>3,828</b> real OLX ads</span>
    <span class="chip">🚘 <b>6</b> car models</span>
  </div>
</div>
""",
    unsafe_allow_html=True,
)
st.write("")

# ------------------------------------------------------------------- inputs
with st.container(border=True):
    st.markdown('<div class="sec">① Describe the car</div>', unsafe_allow_html=True)
    c1, c2 = st.columns(2, gap="large")
    with c1:
        car = st.selectbox("Car model", list(CARS.keys()), index=4, format_func=lambda k: CARS[k])
        fuel = st.radio("Fuel type", ["Petrol", "CNG"], horizontal=True)
    with c2:
        year = st.slider("Model year", 2005, 2018, 2016)
        km = st.slider("Kilometres driven", 1000, 300000, 60000, step=1000, format="%d km")

# --------------------------------------------------------------- calculation
price = predict([car], [year], km, fuel)[0]
low, high = round(max(price - TEST_MAE, 0.5), 2), round(price + TEST_MAE, 2)

age = REF_YEAR - year
parts = [
    ("Base price (intercept)", float(model.intercept_)),
    (f"Car model · {CARS[car]}", COEF.get(f"Model_{car}", 0.0)),
    (f"Age · {age} years", COEF["Age"] * age),
    (f"Mileage · {km:,} km", COEF["KM_k"] * (km / 1000)),
    ("Fuel · " + fuel, COEF["CNG"] * int(fuel == "CNG")),
]
years_axis = list(range(2005, 2019))
curve = predict([car], years_axis, km, fuel)
all_cars = predict(list(CARS.keys()), [year], km, fuel)

# --------------------------------------------------------------- result card
RESULT_HTML = """
<html><head><meta charset="utf-8">
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap" rel="stylesheet">
<style>
*{box-sizing:border-box;margin:0;font-family:'Inter',sans-serif}
body{background:transparent;color:#e5e7eb;padding:6px}
.wrap{position:relative;border-radius:22px;padding:2px;overflow:hidden;
  background:conic-gradient(from var(--a,0deg),#0ea5e9,#8b5cf6,#10b981,#0ea5e9);animation:spin 6s linear infinite}
@property --a{syntax:'<angle>';inherits:false;initial-value:0deg}
@keyframes spin{to{--a:360deg}}
.card{background:linear-gradient(160deg,#0d1730,#0a1224);border-radius:20px;padding:26px 28px;text-align:center;animation:pop .8s ease both}
@keyframes pop{from{opacity:0;transform:scale(.94)}to{opacity:1;transform:none}}
.lab{font-size:.78rem;letter-spacing:.16em;text-transform:uppercase;color:#7dd3fc;font-weight:600}
.price{font-size:clamp(3rem,9vw,5rem);font-weight:800;line-height:1.05;margin:8px 0 2px;
  background:linear-gradient(90deg,#fff,#7dd3fc);-webkit-background-clip:text;background-clip:text;color:transparent}
.price small{font-size:.38em;font-weight:600;color:#9fb3c8;-webkit-text-fill-color:#9fb3c8;margin-left:8px}
.pkr{color:#9fb3c8;font-size:1rem;margin-bottom:16px}
.pkr b{color:#fff}
.range{position:relative;height:10px;border-radius:99px;background:rgba(255,255,255,.1);margin:22px 10px 8px}
.fill{position:absolute;top:0;height:100%;border-radius:99px;background:linear-gradient(90deg,#10b981,#38bdf8,#8b5cf6);width:0;left:0;transition:all 1.4s cubic-bezier(.2,.8,.2,1)}
.dot{position:absolute;top:-5px;width:20px;height:20px;border-radius:50%;background:#fff;box-shadow:0 0 14px #38bdf8;transform:translateX(-50%);left:0;transition:left 1.4s cubic-bezier(.2,.8,.2,1)}
.rl{display:flex;justify-content:space-between;font-size:.82rem;color:#9fb3c8;margin:0 6px}
.rl b{color:#fff}
.tags{display:flex;flex-wrap:wrap;gap:8px;justify-content:center;margin-top:16px}
.t{background:rgba(255,255,255,.07);border:1px solid rgba(255,255,255,.12);border-radius:99px;padding:6px 13px;font-size:.82rem;color:#dbeafe}
</style></head><body>
<div class="wrap"><div class="card">
  <div class="lab">Estimated market price</div>
  <div class="price"><span id="p">0.0</span><small>lakh PKR</small></div>
  <div class="pkr">≈ Rs <b id="r">0</b></div>
  <div class="range"><div class="fill" id="f"></div><div class="dot" id="d"></div></div>
  <div class="rl"><span>Likely low <b>__LOW__ L</b></span><span>Typical range (±__MAE__ lakh)</span><span>Likely high <b>__HIGH__ L</b></span></div>
  <div class="tags"><span class="t">🚗 __CAR__</span><span class="t">📅 __YEAR__</span><span class="t">🛣️ __KM__ km</span><span class="t">⛽ __FUEL__</span></div>
</div></div>
<script>
const price=__PRICE__, low=__LOW__, high=__HIGH__;
const p=document.getElementById('p'), r=document.getElementById('r');
const t0=performance.now(), dur=1400;
function step(t){const k=Math.min((t-t0)/dur,1), e=1-Math.pow(1-k,3);
  p.textContent=(price*e).toFixed(1); r.textContent=Math.round(price*e*100000).toLocaleString('en-PK');
  if(k<1)requestAnimationFrame(step)}
requestAnimationFrame(step);
setTimeout(()=>{const f=document.getElementById('f'),d=document.getElementById('d');
  f.style.left='10%';f.style.width='80%';d.style.left='50%';},80);
</script></body></html>
"""
res = (RESULT_HTML.replace("__PRICE__", str(price)).replace("__LOW__", str(low))
       .replace("__HIGH__", str(high)).replace("__MAE__", str(TEST_MAE))
       .replace("__CAR__", CARS[car]).replace("__YEAR__", str(year))
       .replace("__KM__", f"{km:,}").replace("__FUEL__", fuel))
st.write("")
embed(res, 330)

# ------------------------------------------------------------- insights card
INSIGHT_HTML = """
<html><head><meta charset="utf-8">
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap" rel="stylesheet">
<style>
*{box-sizing:border-box;margin:0;font-family:'Inter',sans-serif}
body{background:transparent;color:#e5e7eb;padding:6px}
.grid{display:grid;grid-template-columns:1fr 1fr;gap:18px}
@media(max-width:760px){.grid{grid-template-columns:1fr}}
.panel{background:rgba(255,255,255,.045);border:1px solid rgba(255,255,255,.12);border-radius:20px;padding:20px 22px;animation:pop .8s ease both}
.full{grid-column:1/-1}
@keyframes pop{from{opacity:0;transform:translateY(20px)}to{opacity:1;transform:none}}
h3{font-size:.8rem;letter-spacing:.14em;text-transform:uppercase;color:#7dd3fc;font-weight:600;margin-bottom:4px}
.sub{font-size:.85rem;color:#8da2b8;margin-bottom:14px}
.row{display:grid;grid-template-columns:210px 1fr 70px;align-items:center;gap:10px;margin:9px 0;font-size:.86rem}
.row .n{color:#cbd5e1;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.bar{height:12px;background:rgba(255,255,255,.07);border-radius:99px;overflow:hidden;position:relative}
.bar i{position:absolute;top:0;height:100%;border-radius:99px;width:0;transition:width 1.2s cubic-bezier(.2,.8,.2,1)}
.val{text-align:right;font-weight:700}
.pos{color:#34d399}.neg{color:#fb7185}.neu{color:#7dd3fc}
.sel .n{color:#fff;font-weight:700}
.tot{display:flex;justify-content:space-between;border-top:1px dashed rgba(255,255,255,.2);margin-top:12px;padding-top:10px;font-weight:800}
svg{width:100%;height:auto;display:block}
.axis{fill:#8da2b8;font-size:11px}
.line{fill:none;stroke:url(#g);stroke-width:3.5;stroke-linecap:round;stroke-dasharray:1400;stroke-dashoffset:1400;animation:draw 2s .2s ease forwards}
@keyframes draw{to{stroke-dashoffset:0}}
.area{opacity:0;animation:fade 1.2s 1.2s forwards}@keyframes fade{to{opacity:1}}
.pt{fill:#0b1220;stroke:#38bdf8;stroke-width:2;opacity:0;animation:fade .6s 1.6s forwards}
.sel-pt{fill:#fff;stroke:#a78bfa;stroke-width:3}
.pulse{fill:none;stroke:#a78bfa;stroke-width:2;animation:pulse 1.8s infinite;transform-box:fill-box;transform-origin:center}
@keyframes pulse{0%{transform:scale(1);opacity:.9}100%{transform:scale(3);opacity:0}}
</style></head><body>
<div class="grid">
  <div class="panel"><h3>Why this price?</h3><div class="sub">How each feature moves the estimate (lakh), holding the others fixed</div><div id="brk"></div></div>
  <div class="panel"><h3>All six cars · same year, km &amp; fuel</h3><div class="sub">Predicted price of each model for your inputs</div><div id="cmp"></div></div>
  <div class="panel full"><h3>Depreciation curve · __CAR__</h3><div class="sub">Predicted price by model year at __KM__ km, __FUEL__</div>
    <svg id="ch" viewBox="0 0 900 300"></svg></div>
</div>
<script>
const parts=__PARTS__, cmp=__CMP__, curve=__CURVE__, yrs=__YEARS__, sel=__SELYEAR__, price=__PRICE__, selCar="__CARKEY__";
const fmt=v=>(v>=0?'+':'−')+Math.abs(v).toFixed(2);
// breakdown
const B=document.getElementById('brk'); const mx=Math.max(...parts.map(p=>Math.abs(p[1])),1);
parts.forEach((p,i)=>{const base=i==0;const w=Math.abs(p[1])/mx*100;
  const cls=base?'neu':(p[1]>=0?'pos':'neg'); const col=base?'#38bdf8':(p[1]>=0?'#34d399':'#fb7185');
  B.insertAdjacentHTML('beforeend',`<div class="row"><div class="n">${p[0]}</div><div class="bar"><i style="background:${col};${p[1]<0&&!base?'right:0':'left:0'}" data-w="${w}"></i></div><div class="val ${cls}">${base?p[1].toFixed(2):fmt(p[1])}</div></div>`)});
B.insertAdjacentHTML('beforeend',`<div class="tot"><span>Estimated price</span><span>${price.toFixed(2)} lakh</span></div>`);
// compare
const C=document.getElementById('cmp'); const cm=Math.max(...cmp.map(c=>c[1]));
[...cmp].sort((a,b)=>b[1]-a[1]).forEach(c=>{const isSel=c[2];
  C.insertAdjacentHTML('beforeend',`<div class="row ${isSel?'sel':''}"><div class="n">${c[0]}</div><div class="bar"><i style="left:0;background:${isSel?'linear-gradient(90deg,#8b5cf6,#38bdf8)':'rgba(148,163,184,.55)'}" data-w="${c[1]/cm*100}"></i></div><div class="val">${c[1].toFixed(1)} L</div></div>`)});
setTimeout(()=>document.querySelectorAll('.bar i').forEach(e=>e.style.width=e.dataset.w+'%'),120);
// chart
const S=document.getElementById('ch'),W=900,H=300,L=46,R=20,T=18,Bt=36;
const ymax=Math.ceil(Math.max(...curve)*1.12), x=y=>L+(y-yrs[0])/(yrs[yrs.length-1]-yrs[0])*(W-L-R), yy=v=>H-Bt-(v/ymax)*(H-T-Bt);
let g=`<defs><linearGradient id="g" x1="0" x2="1"><stop offset="0" stop-color="#fb7185"/><stop offset=".5" stop-color="#a78bfa"/><stop offset="1" stop-color="#34d399"/></linearGradient>
<linearGradient id="ar" x1="0" x2="0" y1="0" y2="1"><stop offset="0" stop-color="#38bdf8" stop-opacity=".35"/><stop offset="1" stop-color="#38bdf8" stop-opacity="0"/></linearGradient></defs>`;
for(let i=0;i<=4;i++){const v=ymax*i/4;g+=`<line x1="${L}" x2="${W-R}" y1="${yy(v)}" y2="${yy(v)}" stroke="rgba(255,255,255,.08)"/><text class="axis" x="${L-8}" y="${yy(v)+4}" text-anchor="end">${v.toFixed(0)}</text>`}
yrs.forEach((y,i)=>{if(i%1==0)g+=`<text class="axis" x="${x(y)}" y="${H-12}" text-anchor="middle">${y}</text>`});
const pts=yrs.map((y,i)=>[x(y),yy(curve[i])]);
const d=pts.map((p,i)=>(i?'L':'M')+p[0].toFixed(1)+' '+p[1].toFixed(1)).join(' ');
g+=`<path class="area" d="${d} L${x(yrs[yrs.length-1])} ${H-Bt} L${x(yrs[0])} ${H-Bt} Z" fill="url(#ar)"/><path class="line" d="${d}"/>`;
pts.forEach((p,i)=>{const s=yrs[i]==sel;
  g+=`<circle class="pt ${s?'sel-pt':''}" cx="${p[0]}" cy="${p[1]}" r="${s?7:4}"><title>${yrs[i]}: ${curve[i].toFixed(1)} lakh</title></circle>`;
  if(s)g+=`<circle class="pulse" cx="${p[0]}" cy="${p[1]}" r="7"/><text x="${p[0]}" y="${p[1]-14}" text-anchor="middle" fill="#fff" font-size="13" font-weight="700">${curve[i].toFixed(1)} L</text>`});
g+=`<text class="axis" x="${L}" y="12">lakh PKR</text>`;
S.innerHTML=g;
</script></body></html>
"""
ins = INSIGHT_HTML
for k, v in {
    "__PARTS__": json.dumps([[a, round(b, 2)] for a, b in parts]),
    "__CMP__": json.dumps([[CARS[k], p, k == car] for k, p in zip(CARS.keys(), all_cars)]),
    "__CURVE__": json.dumps(curve),
    "__YEARS__": json.dumps(years_axis),
    "__SELYEAR__": str(year),
    "__PRICE__": str(price),
    "__CARKEY__": car,
    "__CAR__": CARS[car],
    "__KM__": f"{km:,}",
    "__FUEL__": fuel,
}.items():
    ins = ins.replace(k, v)
embed(ins, 715)

# ------------------------------------------------------------ about section
with st.expander("ℹ️  About the model, data and limitations"):
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Test R²", "0.90")
    m2.metric("Test MAE", "1.24 lakh")
    m3.metric("Test RMSE", "1.83 lakh")
    m4.metric("Training ads", "3,062")
    st.markdown(
        """
**Model:** Multiple Linear Regression fitted by Ordinary Least Squares, with the car model one-hot encoded (Alto is the baseline).
**Features:** age, kilometres (in thousands), CNG flag and car model. **Data:** cleaned OLX Pakistan cash ads, 2005–2018.

**Limitations**
- Only the six car models above, years 2005–2018, petrol or CNG.
- One age and mileage slope is used for every car model, so the estimate is less accurate for expensive cars.
- It does not know condition, city, trim or accident history.
- In the data, age is counted as 2020 − year, so estimates reflect prices from the dataset period, not today's market.
        """
    )

# ------------------------------------------------------------------- footer
st.markdown(
    f"""
<div class="footer">
  <div>Built with <span class="heart">♥</span> using Python, scikit-learn &amp; Streamlit</div>
  <a class="dev" href="{AUTHOR_URL}" target="_blank">👨‍💻 Developed by {AUTHOR}</a>
  <div style="margin-top:10px"><a href="{REPO_URL}" target="_blank">⭐ View source on GitHub</a></div>
  <div class="note">Estimates are for educational purposes only and are not a professional valuation.</div>
</div>
""",
    unsafe_allow_html=True,
)

