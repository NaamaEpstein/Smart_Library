import os
import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
import plotly.express as px
import plotly.graph_objects as go
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder, OrdinalEncoder
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.svm import SVC
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, accuracy_score, f1_score

st.set_page_config(page_title="Smart Library | ספרייה חכמה", page_icon="📚", layout="wide")

# ───────────────────────────── עיצוב ─────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Heebo:wght@300;400;500;600;700;800&display=swap');
.stApp, .stApp p, .stApp h1, .stApp h2, .stApp h3, .stApp h4, .stApp label,
.stApp button, .stApp input, .stApp table {font-family:'Heebo',sans-serif;}
[data-testid="stAppViewContainer"], [data-testid="stSidebar"] {direction:rtl;}
.stApp h1, .stApp h2, .stApp h3, .stApp h4, .stApp p, .stApp label {text-align:right;}
.block-container {padding-top:3.5rem; padding-bottom:3rem; max-width:1250px;}

/* מחוון וגרפים נשארים משמאל לימין כדי שיוצגו נכון */
[data-testid="stSlider"], [data-testid="stPlotlyChart"] {direction:ltr;}
[data-testid="stSlider"] label {direction:rtl; width:100%;}

/* סרגל צד */
[data-testid="stSidebar"][aria-expanded="false"] {min-width:0 !important; width:0 !important; overflow:hidden !important;}
[data-testid="stSidebar"][aria-expanded="false"] > div {display:none !important;}
[data-testid="stSidebar"][data-collapsed="true"] {visibility:hidden !important; overflow:hidden !important;}
[data-testid="stSidebar"] [data-testid="stRadio"] label {white-space:nowrap; padding:6px 4px;}
.brand {font-size:1.45rem; font-weight:800; margin-bottom:2px;}
.brand-sub {font-size:.88rem; opacity:.7; margin-bottom:14px;}

/* כותרת עמוד */
.hero {padding:24px 30px; border-radius:18px; background:linear-gradient(120deg,#102a43,#176b87); margin-bottom:22px;}
.stApp .hero h1 {color:#fff; margin:0; padding:0; font-size:1.9rem; font-weight:800;}
.stApp .hero p {color:#d7ecf2; margin:6px 0 0; font-size:1.02rem;}
.section {font-size:1.25rem; font-weight:700; margin:22px 0 4px; border-right:5px solid #176b87; padding-right:10px;}
.note {opacity:.7; font-size:.92rem; margin:0 0 10px;}

/* כרטיסי מספרים */
.cards {display:grid; grid-template-columns:repeat(auto-fit,minmax(150px,1fr)); gap:14px; margin-bottom:8px;}
.card {background:rgba(128,128,128,.07); border:1px solid rgba(128,128,128,.25); border-radius:14px; padding:16px 18px;}
.card .label {opacity:.75; font-size:.9rem;}
.card .value {font-size:1.9rem; font-weight:800; line-height:1.35;}
.card .sub {opacity:.6; font-size:.82rem;}
.badge {display:inline-block; padding:2px 12px; border-radius:999px; font-size:1rem; font-weight:700;}
.badge.High {background:#dcf4e4; color:#146c37;}
.badge.Medium {background:#fdefd3; color:#8a5a00;}
.badge.Low {background:#e8edf3; color:#465568;}

.stApp [data-testid="stFormSubmitButton"] button {width:100%; padding:.65rem; font-weight:700; font-size:1.05rem;}
</style>
""", unsafe_allow_html=True)

DATA_PATH = os.path.join(os.path.dirname(__file__), "data", "library_dataset.csv")
REFERENCE_YEAR = 2024
NUM_FEATURES = ["pages", "author_popularity", "available_copies", "previous_month_borrows",
                "borrows_last_3_months", "borrows_last_6_months", "avg_borrow_days",
                "book_age", "borrows_per_copy", "borrow_trend"]
COND_ORDER = ["Poor", "Fair", "Good", "Excellent"]
CLASS_ORDER = ["Low", "Medium", "High"]
REG_FEATURES = NUM_FEATURES + ["condition", "genre", "language"]

@st.cache_data
def load_data():
    d = pd.read_csv(DATA_PATH)
    return d

def add_features(d):
    d = d.copy()
    d["book_age"] = REFERENCE_YEAR - d["year_published"]
    d["borrows_per_copy"] = d["previous_month_borrows"] / d["available_copies"].replace(0, np.nan)
    d["borrow_trend"] = d["previous_month_borrows"] / (d["borrows_last_3_months"] / 3 + 1)
    return d

@st.cache_resource
def train_models():
    raw = load_data()
    data = add_features(raw)
    train = data[data["month"].fillna(0) <= 9].copy()
    test = data[data["month"].fillna(0) > 9].copy()

    # Fill missing values using training rows only, consistent with the notebook.
    numeric = train.select_dtypes(include="number").columns
    categorical = train.select_dtypes(exclude="number").columns
    medians = train[numeric].median()
    modes = train[categorical].mode().iloc[0]
    for frame in (train, test):
        frame[numeric] = frame[numeric].fillna(medians)
        frame[categorical] = frame[categorical].fillna(modes)
    # Recreate engineered features after imputation to ensure complete inputs.
    train = add_features(train)
    test = add_features(test)

    reg_prep = ColumnTransformer([
        ("num", Pipeline([("imputer", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), NUM_FEATURES),
        ("ord", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                          ("encode", OrdinalEncoder(categories=[COND_ORDER])),
                          ("scale", StandardScaler())]), ["condition"]),
        ("nom", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                          ("encode", OneHotEncoder(handle_unknown="ignore"))]), ["genre", "language"])
    ])
    reg = Pipeline([("prep", reg_prep), ("model", LinearRegression())])
    reg.fit(train[REG_FEATURES], train["expected_demand_next_month"])
    ytest = test["expected_demand_next_month"]
    rpred = reg.predict(test[REG_FEATURES])
    reg_metrics = {
        "MAE": float(mean_absolute_error(ytest, rpred)),
        "RMSE": float(np.sqrt(mean_squared_error(ytest, rpred))),
        "R2": float(r2_score(ytest, rpred))
    }

    clf_prep = ColumnTransformer([
        ("num", Pipeline([("imputer", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), NUM_FEATURES),
        ("ord", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                          ("encode", OrdinalEncoder(categories=[COND_ORDER])),
                          ("scale", StandardScaler())]), ["condition"]),
        ("nom", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                          ("encode", OneHotEncoder(handle_unknown="ignore"))]), ["genre", "language"])
    ])
    clf = Pipeline([("prep", clf_prep), ("model", SVC(C=1000, gamma="scale", kernel="linear"))])
    clf.fit(train[REG_FEATURES], train["popularity_level"])
    ctest = test["popularity_level"]
    cpred = clf.predict(test[REG_FEATURES])
    clf_metrics = {
        "Accuracy": float(accuracy_score(ctest, cpred)),
        "F1 Macro": float(f1_score(ctest, cpred, average="macro"))
    }
    return reg, clf, data, reg_metrics, clf_metrics

try:
    df = load_data()
    reg_model, clf_model, model_data, reg_metrics, clf_metrics = train_models()
except Exception as e:
    st.error(f"שגיאה בטעינת הנתונים או באימון המודלים: {e}")
    st.stop()

# ─────────────────────────── תצוגה בעברית ───────────────────────────
# התרגומים משמשים לתצוגה בלבד; למודלים מועברים הערכים המקוריים.
GENRE_HE = {"Adventure":"הרפתקאות", "Biography":"ביוגרפיה", "Children":"ילדים", "Drama":"דרמה",
            "Fantasy":"פנטזיה", "Fiction":"סיפורת", "History":"היסטוריה", "Mystery":"מסתורין",
            "Philosophy":"פילוסופיה", "Poetry":"שירה", "Psychology":"פסיכולוגיה", "Romance":"רומנטיקה",
            "Science":"מדע", "Self-Help":"עזרה עצמית", "Technology":"טכנולוגיה", "Thriller":"מתח"}
LANG_HE = {"Arabic":"ערבית", "English":"אנגלית", "French":"צרפתית", "Hebrew":"עברית",
           "Russian":"רוסית", "Spanish":"ספרדית"}
COND_HE = {"Poor":"גרוע", "Fair":"סביר", "Good":"טוב", "Excellent":"מצוין"}
CLASS_HE = {"Low":"נמוכה", "Medium":"בינונית", "High":"גבוהה"}


def hero(title, subtitle):
    st.markdown(f'<div class="hero"><h1>{title}</h1><p>{subtitle}</p></div>', unsafe_allow_html=True)


def section(title, note=None):
    st.markdown(f'<div class="section">{title}</div>', unsafe_allow_html=True)
    if note:
        st.markdown(f'<p class="note">{note}</p>', unsafe_allow_html=True)


def cards(items):
    html = "".join(f'<div class="card"><div class="label">{label}</div><div class="value">{value}</div>'
                   f'<div class="sub">{sub}</div></div>' for label, value, sub in items)
    st.markdown(f'<div class="cards">{html}</div>', unsafe_allow_html=True)


def badge(level):
    return f'<span class="badge {level}">{CLASS_HE.get(level, level)}</span>'


def download(frame, filename, key, label="⬇️ הורדה כקובץ CSV"):
    # utf-8-sig כדי שהעברית תוצג נכון ב-Excel
    st.download_button(label, frame.to_csv(index=False).encode("utf-8-sig"), f"{filename}.csv", "text/csv", key=key)


def table(frame, filename):
    # העמודות מוצגות מימין לשמאל; הקובץ להורדה נשמר בסדר הרגיל
    st.dataframe(frame, column_order=list(frame.columns)[::-1], hide_index=True, use_container_width=True)
    download(frame, filename, f"dl_{filename}")


def chart(fig, filename, height=360):
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=40, b=10))
    fig.update_xaxes(automargin=True)
    fig.update_yaxes(automargin=True)
    st.plotly_chart(fig, use_container_width=True, config={
        "displayModeBar": True, "displaylogo": False,
        "toImageButtonOptions": {"format": "png", "filename": filename, "scale": 2}})
    # הנתונים שמאחורי הגרף
    trace = fig.data[0]
    if trace.type == "pie":
        data = pd.DataFrame({"קטגוריה": trace.labels, "ערך": trace.values})
    else:
        x_name = fig.layout.xaxis.title.text or "x"
        y_name = fig.layout.yaxis.title.text or "y"
        data = pd.DataFrame({x_name: trace.x, y_name: trace.y})
    download(data, filename, f"dl_{filename}", "⬇️ הורדת נתוני הגרף")


def chart_box(title):
    box = st.container(border=True)
    box.markdown(f"**{title}**")
    return box


# ───────────────────────────── ניווט ─────────────────────────────
st.sidebar.markdown('<div class="brand">📚 ספרייה חכמה</div><div class="brand-sub">Smart Library</div>',
                    unsafe_allow_html=True)
PAGES = {"לוח בקרה":"📊", "חיזוי עבור ספר":"🔮", "המלצות למנהל הספרייה":"💡", "אודות המודלים":"🧠"}
page = st.sidebar.radio("ניווט במערכת", list(PAGES), format_func=lambda p: f"{PAGES[p]}  {p}",
                        label_visibility="collapsed")

# גלילה לראש העמוד רק בלחיצה על עמוד בתפריט, ולא בזמן ריצה מחדש.
# הקוד מותקן פעם אחת בחלון הראשי, ונעצר מיד כשהמשתמש מתחיל לגלול.
components.html(
    """
    <script>
    try {
        const doc = window.parent.document;
        if (!doc.getElementById('lib-scroll')) {
            const s = doc.createElement('script');
            s.id = 'lib-scroll';
            s.textContent = `
                (() => {
                    let timers = [];
                    const stop = () => { timers.forEach(clearTimeout); timers = []; };
                    const toTop = () => document
                        .querySelectorAll('[data-testid="stMain"], [data-testid="stAppViewContainer"]')
                        .forEach(el => el.scrollTo({top: 0, behavior: 'instant'}));
                    ['wheel', 'touchstart', 'keydown', 'mousedown']
                        .forEach(e => window.addEventListener(e, stop, {capture: true, passive: true}));
                    document.addEventListener('click', ev => {
                        if (!ev.target.closest('[data-testid="stSidebar"] label')) return;
                        stop();
                        toTop();
                        timers = [50, 150, 300, 600].map(ms => setTimeout(toTop, ms));
                    }, true);
                })();`;
            doc.head.appendChild(s);
        }
    } catch (e) {
        // אם הדפדפן חוסם, הניווט ממשיך לעבוד כרגיל
    }
    </script>
    """,
    height=0,
    width=0,
)

st.sidebar.markdown("---")
st.sidebar.caption("מערכת תומכת החלטה לניהול אוסף הספרייה")

# ─────────────────────────── לוח בקרה ───────────────────────────
if page == "לוח בקרה":
    hero("📊 לוח בקרה", "תמונת מצב של אוסף הספרים, דפוסי ההשאלה והפופולריות")
    total = len(df)
    high_pct = (df["popularity_level"] == "High").mean() * 100
    cards([
        ("ספרים במאגר", f"{total:,}", "כלל הרשומות"),
        ("ז'אנרים", df["genre"].nunique(), f"ב-{df['language'].nunique()} שפות"),
        ("ממוצע השאלות", f"{df['previous_month_borrows'].mean():.1f}", "לספר, בחודש הקודם"),
        ("פופולריות גבוהה", f"{high_pct:.1f}%", "מכלל הספרים"),
    ])

    section("הרכב האוסף")
    a, b = st.columns([3, 2])
    with a:
        with chart_box("מספר הספרים לפי ז'אנר"):
            gc = df["genre"].map(GENRE_HE).value_counts().rename_axis("ז'אנר").reset_index(name="מספר ספרים")
            fig = px.bar(gc.iloc[::-1], x="מספר ספרים", y="ז'אנר", orientation="h", text="מספר ספרים")
            fig.update_traces(marker=dict(color=gc["מספר ספרים"].iloc[::-1], coloraxis="coloraxis"),
                              textposition="outside", cliponaxis=False)
            chart(fig, "books_by_genre", 460)
    with b:
        with chart_box("התפלגות לפי רמת פופולריות"):
            pc = (df["popularity_level"].value_counts().reindex(CLASS_ORDER).fillna(0)
                  .rename(index=CLASS_HE).rename_axis("רמה").reset_index(name="מספר ספרים"))
            fig = px.pie(pc, names="רמה", values="מספר ספרים", hole=.48)
            fig.update_traces(textinfo="percent+label", sort=False)
            fig.update_layout(showlegend=False)
            chart(fig, "popularity_levels", 460)

    section("דפוסי השאלה")
    a, b = st.columns(2)
    with a:
        with chart_box("ממוצע השאלות לפי שפה"):
            lang = df.groupby("language", as_index=False)["previous_month_borrows"].mean().sort_values("previous_month_borrows", ascending=False)
            lang["language"] = lang["language"].map(LANG_HE)
            fig = px.bar(lang, x="language", y="previous_month_borrows", text_auto=".1f",
                         labels={"language":"שפה", "previous_month_borrows":"ממוצע השאלות"})
            chart(fig, "borrows_by_language")
    with b:
        with chart_box("ממוצע ההשאלות לפי חודש"):
            monthly = df.groupby("month", as_index=False)["previous_month_borrows"].mean().sort_values("month")
            fig = px.line(monthly, x="month", y="previous_month_borrows", markers=True,
                          labels={"month":"חודש", "previous_month_borrows":"ממוצע השאלות"})
            fig.update_xaxes(dtick=1)
            chart(fig, "borrows_by_month")

    section("נתונים מעניינים משלב ה-EDA")
    st.info("במחברת נמצא כי שלושת משתני ההשאלות ההיסטוריים קשורים חזק לביקוש הצפוי. בנוסף, ההתפלגות בין הז'אנרים די אחידה, והעברית היא השפה הנפוצה ביותר באוסף.", icon="🔎")
    st.caption("הגרפים מחושבים ישירות מקובץ הנתונים שסופק.")

# ─────────────────────────── חיזוי ───────────────────────────
elif page == "חיזוי עבור ספר":
    hero("🔮 חיזוי עבור ספר", "בחרו ספר קיים או הזינו ספר חדש, וקבלו תחזית ביקוש ופופולריות")
    mode = st.radio("איך תרצו להזין את הספר?", ["בחירת ספר קיים במאגר", "הזנת ספר חדש"], horizontal=True)
    sample = None
    actual = None
    if mode == "בחירת ספר קיים במאגר":
        book_id = st.selectbox("בחרו מזהה ספר (אפשר להקליד לחיפוש)", sorted(df["book_id"].dropna().unique()))
        row = df[df["book_id"] == book_id].iloc[0]
        sample = row.to_dict()
        actual = row
    else:
        genres = sorted(df["genre"].dropna().unique().tolist(), key=lambda g: GENRE_HE.get(g, g))
        languages = sorted(df["language"].dropna().unique().tolist(), key=lambda v: LANG_HE.get(v, v))
        with st.form("new_book"):
            st.markdown("#### 📖 פרטי הספר")
            x1, x2, x3 = st.columns(3)
            with x1:
                genre = st.selectbox("ז'אנר", genres, format_func=lambda g: GENRE_HE.get(g, g))
                pages = st.number_input("מספר עמודים", 1, 3000, 300)
            with x2:
                language = st.selectbox("שפה", languages, format_func=lambda v: LANG_HE.get(v, v))
                year = st.number_input("שנת הוצאה", 1000, 2026, 2015)
            with x3:
                condition = st.selectbox("מצב הספר", COND_ORDER, index=3, format_func=COND_HE.get)
                author_pop = st.slider("פופולריות המחבר", 0.0, 10.0, 5.0, .1)
            st.markdown("#### 🔁 נתוני השאלה")
            x1, x2, x3 = st.columns(3)
            with x1:
                prev = st.number_input("השאלות בחודש הקודם", 0, 1000, 40)
                copies = st.number_input("עותקים זמינים", 1, 500, 4)
            with x2:
                bor3 = st.number_input("השאלות ב-3 החודשים האחרונים", 0, 3000, 120)
                avgdays = st.number_input("משך השאלה ממוצע (ימים)", 1, 365, 21)
            with x3:
                bor6 = st.number_input("השאלות ב-6 החודשים האחרונים", 0, 6000, 240)
            submitted = st.form_submit_button("🔮 חשב תחזית", type="primary")
        if submitted:
            sample = {"pages":pages,"year_published":year,"author_popularity":author_pop,
                      "available_copies":copies,"previous_month_borrows":prev,
                      "borrows_last_3_months":bor3,"borrows_last_6_months":bor6,
                      "avg_borrow_days":avgdays,"condition":condition,"genre":genre,"language":language}

    if sample is not None:
        inp = pd.DataFrame([sample])
        inp = add_features(inp)
        demand = max(0, float(reg_model.predict(inp[REG_FEATURES])[0]))
        popularity = clf_model.predict(inp[REG_FEATURES])[0]

        section("התחזית")
        items = [("השאלות צפויות בחודש הבא", f"{demand:.0f}",
                  f"בפועל: {actual['expected_demand_next_month']:.0f}" if actual is not None else "אומדן המודל"),
                 ("רמת פופולריות חזויה", badge(str(popularity)),
                  f"בפועל: {CLASS_HE.get(actual['popularity_level'])}" if actual is not None else "אומדן המודל"),
                 ("ביקוש חזוי לכל עותק", f"{demand / max(1, sample['available_copies']):.1f}",
                  f"{sample['available_copies']:.0f} עותקים זמינים")]
        cards(items)
        result = {"מזהה ספר": int(actual["book_id"])} if actual is not None else {}
        result.update({"ז'אנר": GENRE_HE.get(sample["genre"], sample["genre"]),
                       "שפה": LANG_HE.get(sample["language"], sample["language"]),
                       "השאלות צפויות בחודש הבא": round(demand),
                       "רמת פופולריות חזויה": CLASS_HE.get(str(popularity), str(popularity)),
                       "עותקים זמינים": int(sample["available_copies"])})
        download(pd.DataFrame([result]), "prediction", "dl_prediction", "⬇️ הורדת התחזית")
        st.caption("התחזית היא אומדן סטטיסטי על בסיס מאפייני הספר והיסטוריית ההשאלות, ולא התחייבות. "
                   "הביקוש מחושב ב-Linear Regression והפופולריות ב-SVM.")
        if actual is not None and actual["month"] <= 9:
            st.caption("שימו לב: רשומה זו (חודשים 1–9) שימשה לאימון המודלים, ולכן ההשוואה לערך בפועל אינה בדיקה עצמאית.")

    if actual is not None:
        def show(column, value):
            if pd.isna(value):
                return "חסר"
            translate = {"genre": GENRE_HE, "language": LANG_HE, "condition": COND_HE}
            if column in translate:
                return translate[column].get(value, value)
            if column == "author_popularity":
                return f"{value:.2f}"
            return f"{value:.0f}"

        groups = {
            "📖 פרטי הספר": {"genre":"ז'אנר", "language":"שפה", "year_published":"שנת הוצאה לאור",
                            "pages":"מספר עמודים", "condition":"מצב הספר",
                            "author_popularity":"פופולריות המחבר", "available_copies":"עותקים זמינים"},
            "🔁 היסטוריית השאלות": {"month":"חודש ברשומה", "previous_month_borrows":"בחודש הקודם",
                                   "borrows_last_3_months":"ב-3 החודשים האחרונים",
                                   "borrows_last_6_months":"ב-6 החודשים האחרונים",
                                   "avg_borrow_days":"משך השאלה ממוצע (ימים)"},
        }
        section("פרטי הספר שנבחר")
        for col, (title, fields) in zip(st.columns(2), groups.items()):
            with col:
                st.markdown(f"**{title}**")
                table(pd.DataFrame({"מאפיין": list(fields.values()),
                                    "ערך": [str(show(c, actual[c])) for c in fields]}),
                      f"book_{int(actual['book_id'])}_{'details' if 'genre' in fields else 'history'}")

# ─────────────────────────── המלצות ───────────────────────────
elif page == "המלצות למנהל הספרייה":
    hero("💡 המלצות למנהל הספרייה", "תובנות מבוססות נתונים לתכנון מלאי והקצאת משאבים")
    rec = add_features(df.copy())
    rec["predicted_demand"] = np.maximum(0, reg_model.predict(rec[REG_FEATURES]))
    rec["predicted_popularity"] = clf_model.predict(rec[REG_FEATURES])
    rec["demand_per_copy"] = rec["predicted_demand"] / rec["available_copies"].clip(lower=1)
    st.warning("ההמלצות הן כלי עזר לקבלת החלטות. לפני רכישה יש לבדוק גם תקציב, רשימות המתנה, עונתיות ומדיניות רכש.", icon="⚠️")

    tab1, tab2, tab3 = st.tabs(["📈 הגדלת מלאי", "📉 ירידה בהשאלות", "🏷️ ז'אנרים מבוקשים"])
    with tab1:
        section("ספרים שכדאי לבדוק הגדלת מלאי עבורם",
                "עשרת הספרים עם הביקוש החזוי הגבוה ביותר. הביקוש לעותק מראה את הלחץ על העותקים הקיימים.")
        top = rec.sort_values(["predicted_demand","demand_per_copy"], ascending=False).head(10)
        table(pd.DataFrame({
            "מזהה ספר": top["book_id"],
            "ז'אנר": top["genre"].map(GENRE_HE),
            "שפה": top["language"].map(LANG_HE),
            "עותקים זמינים": top["available_copies"],
            "ביקוש חזוי": top["predicted_demand"].round().astype(int),
            "ביקוש לעותק": top["demand_per_copy"].round(1),
            "פופולריות חזויה": top["predicted_popularity"].map(CLASS_HE),
        }), "stock_recommendations")
    with tab2:
        section("ספרים עם ירידה במגמת ההשאלות",
                "מדד מגמה נמוך מ-0.8: ההשאלות בחודש הקודם נמוכות מהממוצע של 3 החודשים האחרונים.")
        declining = rec[rec["borrow_trend"] < 0.8].sort_values("borrow_trend").head(10)
        if declining.empty:
            st.success("לא נמצאו ספרים העומדים בסף הירידה שהוגדר.")
        else:
            table(pd.DataFrame({
                "מזהה ספר": declining["book_id"],
                "ז'אנר": declining["genre"].map(GENRE_HE),
                "השאלות בחודש הקודם": declining["previous_month_borrows"],
                "השאלות ב-3 חודשים": declining["borrows_last_3_months"],
                "מדד מגמה": declining["borrow_trend"].round(2),
                "ביקוש חזוי": declining["predicted_demand"].round().astype(int),
            }), "declining_books")
    with tab3:
        section("ממוצע ביקוש חזוי לפי ז'אנר")
        genres = rec.groupby("genre", as_index=False).agg(avg_demand=("predicted_demand","mean"), books=("book_id","count")).sort_values("avg_demand")
        genres["genre"] = genres["genre"].map(GENRE_HE)
        with st.container(border=True):
            fig = px.bar(genres, x="avg_demand", y="genre", orientation="h", text_auto=".1f",
                         color="books",
                         labels={"genre":"ז'אנר", "avg_demand":"ביקוש חזוי ממוצע", "books":"מספר ספרים"})
            chart(fig, "predicted_demand_by_genre", 520)

# ─────────────────────────── אודות ───────────────────────────
else:
    hero("🧠 אודות המודלים", "המודלים שנבחרו במחברת הפרויקט")
    a, b = st.columns(2)
    with a:
        section("חיזוי ביקוש – Regression")
        st.markdown("המודל שנבחר: **Linear Regression**")
        cards([("MAE", f"{reg_metrics['MAE']:.2f}", "טעות ממוצעת בהשאלות"),
               ("RMSE", f"{reg_metrics['RMSE']:.2f}", "מדגיש טעויות גדולות"),
               ("R²", f"{reg_metrics['R2']:.3f}", "שונות מוסברת")])
    with b:
        section("חיזוי פופולריות – Classification")
        st.markdown("המודל שנבחר: **SVM עם kernel ליניארי**, C=1000")
        cards([("Accuracy", f"{clf_metrics['Accuracy']:.3f}", "שיעור התחזיות הנכונות"),
               ("F1 Macro", f"{clf_metrics['F1 Macro']:.3f}", "ממוצע על שלוש הרמות")])
    st.caption("המדדים מחושבים בעת הרצת המערכת, על חלוקת האימון/בדיקה הכרונולוגית.")
    section("חלוקת הנתונים והמאפיינים")
    st.write("החלוקה נעשתה כרונולוגית: חודשים 1–9 לאימון וחודשים 10–12 לבדיקה. משתני המטרה והמזהה אינם משמשים כמאפיינים. נוצרו גם book_age, borrows_per_copy ו-borrow_trend.")
    st.info("בקובץ הנתונים קיימות שלוש רמות פופולריות בלבד: Low, Medium ו-High. לא קיימת קטגוריית Top, ולכן המערכת אינה מציגה או מנבאת אותה.", icon="ℹ️")
