"""売上予測アプリ - Streamlit メインファイル"""
import os
import sys
from datetime import date, timedelta

import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
import streamlit as st
from PIL import Image as PILImage
from dotenv import load_dotenv

load_dotenv()
sys.path.insert(0, os.path.dirname(__file__))

from src.data_loader import load_from_google_sheets, load_from_google_sheets_horizontal, load_from_csv, generate_sample_data, write_forecast_to_sheets
from src.trends import fetch_google_trends, estimate_future_trends
from src.weather import fetch_historical_weather, fetch_forecast_weather, estimate_future_weather_from_history
from src.holidays import add_holiday_features, build_prophet_holidays
from src.model import (build_features, train_model, make_future_df, evaluate_model,
                       detect_closed_days, apply_closed_days,
                       adjust_by_manual_monthly_avg, apply_weekday_weekend_correction,
                       apply_obon_boost, apply_min_daily_floor, get_monthly_baseline_table)
from src.rice_logic import (chazuke_servings_from_sales,
                            fresh_go_demand_from_sales, optimal_cook_go)

_logo_path = os.path.join(os.path.dirname(__file__), "assets", "fish_logo.png")
_page_icon = PILImage.open(_logo_path) if os.path.exists(_logo_path) else "🍚"

st.set_page_config(
    page_title="Kichiくん",
    page_icon=_page_icon,
    layout="wide",
)

# ─── パスワード認証 ───────────────────────────────────────────────
def check_password():
    if "authenticated" not in st.session_state:
        st.session_state["authenticated"] = False
    if st.session_state["authenticated"]:
        return True
    try:
        correct_password = st.secrets["app_password"]
    except Exception:
        correct_password = None
    if correct_password is None:
        st.session_state["authenticated"] = True
        return True
    st.title("🔐 ログイン")
    password = st.text_input("パスワードを入力してください", type="password")
    if st.button("ログイン"):
        if password == correct_password:
            st.session_state["authenticated"] = True
            st.rerun()
        else:
            st.error("パスワードが違います")
    return False

if not check_password():
    st.stop()

# ─── サイドバー設定 ────────────────────────────────────────────────

# ① 予測を実行ボタン（最上部）
run_button = st.sidebar.button("🔮 予測を実行", type="primary", use_container_width=True)

# ② スプレッドシートに書き込むボタン（仮置き・ハンドラは後で）
_write_clicked = st.sidebar.button("📤 スプレッドシートに書き込む", use_container_width=True)

st.sidebar.markdown("---")

# ③ 予測設定
st.sidebar.subheader("📅 予測設定")
# 11月以降は「翌年10月期」に入っているので、デフォルトの対象年を翌年にする
_default_fy = date.today().year + 1 if date.today().month >= 11 else date.today().year
forecast_year = st.sidebar.number_input(
    "予測対象年", value=_default_fy, min_value=2024, max_value=2030,
    help="期表示では「前年11月〜対象年10月」を1期として表示します（漆原商店の会計年度）",
)
base_year = forecast_year - 1

st.sidebar.markdown("---")

# ④ 前年比・月次実績設定
st.sidebar.subheader("📈 前年比・月次実績設定")
growth_rate = 0.0
manual_monthly_avg = {}

growth_pct = st.sidebar.slider(
    f"前年（{base_year}年）比",
    min_value=-30, max_value=50, value=10, step=1,
    format="%d%%",
    help="0%=前年と同じ、+10%=前年より10%増を想定",
)
growth_rate = growth_pct / 100.0
if growth_pct > 0:
    st.sidebar.success(f"前年比 +{growth_pct}%（増収想定）")
elif growth_pct < 0:
    st.sidebar.warning(f"前年比 {growth_pct}%（減収想定）")
else:
    st.sidebar.info("前年並みを想定")

st.sidebar.caption("各月の「営業日あたりの売上平均」（初期値: 2025年実績）")
default_avgs = {
    1: 33199, 2: 33678, 3: 34838,
    4: 35974, 5: 36819, 6: 26304,
    7: 35529, 8: 54293, 9: 40670,
    10: 31767, 11: 33701, 12: 26900,
}
month_names = {1:"1月",2:"2月",3:"3月",4:"4月",5:"5月",6:"6月",
               7:"7月",8:"8月",9:"9月",10:"10月",11:"11月",12:"12月"}
cols_a, cols_b = st.sidebar.columns(2)
for m in range(1, 13):
    col = cols_a if m % 2 == 1 else cols_b
    val = col.number_input(
        month_names[m], value=default_avgs[m],
        step=500, key=f"manual_avg_{m}",
    )
    manual_monthly_avg[m] = val

st.sidebar.markdown("---")

# ⑤ お盆設定
st.sidebar.subheader("🏮 お盆ウィーク設定（8月）")
obon_multiplier = st.sidebar.slider(
    "お盆期間（8/10〜18）の売上倍率",
    min_value=1.0, max_value=3.0, value=1.8, step=0.1,
    help="通常日を1.0とした場合のお盆期間の売上比率。8月の月合計は変わりません。",
)

st.sidebar.markdown("---")

# ⑥ 下限設定
st.sidebar.subheader("🛡️ 営業日平均の下限設定")
min_monthly_avg = st.sidebar.number_input(
    "月間 営業日平均の下限（円）",
    value=26_000, step=1_000,
    help="月間の営業日平均がこの金額を下回る月は底上げします。",
)
min_annual_avg = st.sidebar.number_input(
    "年間 営業日平均の下限（円）",
    value=35_000, step=1_000,
    help="年間の営業日平均がこの金額を下回る場合、全体を底上げします。",
)
st.sidebar.caption("個々の日の売上は変動します（¥8,000台の日も許容）")

st.sidebar.markdown("---")

# ⑦ 店舗の場所
st.sidebar.subheader("📍 店舗の場所（天候取得用）")
location_name = st.sidebar.text_input("地名", value=os.getenv("LOCATION_NAME", "館山"))
lat = st.sidebar.number_input("緯度", value=float(os.getenv("LATITUDE", 34.9958)), format="%.4f")
lon = st.sidebar.number_input("経度", value=float(os.getenv("LONGITUDE", 139.8687)), format="%.4f")

st.sidebar.markdown("---")

# ⑧ 詳細設定
with st.sidebar.expander("⚙️ 詳細設定"):
    changepoint_prior = st.slider(
        "トレンド感度", min_value=0.001, max_value=0.1,
        value=0.01, step=0.001, format="%.3f",
    )
    use_sales_cap = st.checkbox("売上の上限・下限を設定する", value=False)
    sales_cap = sales_floor = None
    if use_sales_cap:
        sales_cap = st.number_input("1日の売上上限（円）", value=500_000, step=10_000)
        sales_floor = st.number_input("1日の売上下限（円）", value=30_000, step=5_000)

st.sidebar.markdown("---")

# ⑨ データ設定（最下部）
st.sidebar.subheader("⚙️ データ設定")
data_source = st.sidebar.radio(
    "データソース",
    ["Google スプレッドシート", "CSV ファイル", "サンプルデータで試す"],
)

if data_source == "Google スプレッドシート":
    try:
        _default_sid = st.secrets.get("spreadsheet_id", os.getenv("SPREADSHEET_ID", ""))
    except Exception:
        _default_sid = os.getenv("SPREADSHEET_ID", "")
    spreadsheet_id = st.sidebar.text_input(
        "スプレッドシート ID",
        value=_default_sid,
        help="URLの /d/XXXXX/edit の XXXXX 部分",
    )
    cred_path = st.sidebar.text_input(
        "サービスアカウント JSON パス",
        value=os.getenv("GOOGLE_SHEETS_CREDENTIALS_PATH", "credentials.json"),
    )
    sheet_name = st.sidebar.text_input("シート名（空欄で先頭シート）", value="")
    layout_type = st.sidebar.radio(
        "データの並び方",
        ["縦（日付と売上が列）", "横（日付と売上が行）"],
        index=1,
        help="縦：A列=日付・B列=売上 / 横：2行目=日付・24行目=総売上 のような配置",
    )
    if layout_type == "縦（日付と売上が列）":
        date_col_idx = st.sidebar.number_input("日付の列番号（A列=0）", value=0, min_value=0)
        sales_col_idx = st.sidebar.number_input("売上の列番号（B列=1）", value=1, min_value=0)
        header_row = st.sidebar.number_input("ヘッダー行数", value=1, min_value=0)
    else:
        date_row_idx = st.sidebar.number_input("日付の行番号", value=2, min_value=1,
                                               help="スプレッドシートの行番号をそのまま入力")
        sales_row_idx = st.sidebar.number_input("売上の行番号", value=30, min_value=1,
                                                help="スプレッドシートの行番号をそのまま入力")
        start_col_idx = st.sidebar.number_input("データ開始列番号（A列=0）", value=4, min_value=0,
                                                help="E列から始まる場合は4")

elif data_source == "CSV ファイル":
    uploaded_file = st.sidebar.file_uploader("CSV ファイルをアップロード", type=["csv"])
    date_col_name = st.sidebar.text_input("日付列名", value="date")
    sales_col_name = st.sidebar.text_input("売上列名", value="sales")

# ② 書き込みボタンのハンドラ（全変数定義後）
if _write_clicked:
    if data_source != "Google スプレッドシート":
        st.sidebar.warning("Google スプレッドシート使用時のみ有効です。")
    elif "forecast_cache" not in st.session_state:
        st.sidebar.warning("先に「予測を実行」を押してください。")
    else:
        _fc = st.session_state["forecast_cache"]
        # 期（前年11月〜）をまたぐ運用のため、前年分の予測があれば結合して書き込む
        _write_df = _fc["forecast_year_df"]
        if _fc.get("prev_year_df") is not None:
            _write_df = pd.concat(
                [_fc["prev_year_df"], _write_df], ignore_index=True
            ).drop_duplicates(subset=["ds"]).sort_values("ds")
        try:
            result = write_forecast_to_sheets(
                spreadsheet_id=spreadsheet_id,
                credentials_path=cred_path,
                forecast_df=_write_df,
                sheet_name=sheet_name or None,
                date_row=date_row_idx,
                target_row=23,
                start_col=start_col_idx,
            )
            if result["written"] > 0:
                st.sidebar.success(f"✅ {result['written']}件 書き込み完了")
            else:
                st.sidebar.warning(
                    f"⚠️ 0件でした\n"
                    f"日付サンプル: {', '.join(result['date_sample'])}\n"
                    f"有効列数: {result['total_cols']}"
                )
        except Exception as e:
            st.sidebar.error(f"エラー: {e}")


# ─── メインエリア ────────────────────────────────────────────────

# 円形「予測を実行」ボタン用 CSS
# メインエリア内の primary ボタンのみ対象（サイドバーは stSidebar 内なので除外される）
st.markdown("""
<style>
[data-testid="stMain"] [data-testid="stBaseButton-primary"] {
    background-color: #FF0000 !important;
    color: white !important;
    border: none !important;
    border-radius: 50% !important;
    width: 92px !important;
    height: 92px !important;
    min-height: unset !important;
    font-size: 1.05em !important;
    font-weight: bold !important;
    line-height: 1.45 !important;
    padding: 0 !important;
    box-shadow: 0 3px 10px rgba(255,0,0,0.4) !important;
    white-space: pre-line !important;
    transition: all 0.15s ease !important;
}
[data-testid="stMain"] [data-testid="stBaseButton-primary"]:hover {
    background-color: #cc0000 !important;
    transform: scale(1.07) !important;
    box-shadow: 0 5px 16px rgba(255,0,0,0.55) !important;
}
</style>
""", unsafe_allow_html=True)

_title_col, _text_col, _btn_col = st.columns([1, 7, 2])
with _title_col:
    if os.path.exists(_logo_path):
        st.image(_logo_path, width=90)
with _text_col:
    st.markdown("<h1 style='margin-bottom:0'>Kichi<span style='font-size:0.55em;vertical-align:middle'>くん</span></h1>", unsafe_allow_html=True)
    st.caption(f"曜日・祝日・天候・気温を加味した日次売上予測 | 予測対象: {forecast_year}年10月期（{forecast_year - 1}/11〜{forecast_year}/10）")
with _btn_col:
    run_button_circle = st.button("予測を\n実行", key="run_circle", type="primary")

run_button = run_button or run_button_circle

if not run_button and "forecast_cache" not in st.session_state:
    st.info("👈 左のサイドバーで設定を行い、「予測を実行」ボタンを押してください。")
    st.markdown("""
    ### このアプリでできること
    - 過去の日次売上データを読み込み
    - **曜日**・**祝日**・**天候**・**気温**の影響を学習
    - 今年1年間の日次売上を予測
    - 売上に影響する要因の分解グラフを表示
    - 月次・週次サマリーの表示
    - **炊飯量の目安を提案**（朝イチ・追加分）

""")
    st.stop()

# ─── キャッシュ読み込み or 新規計算 ─────────────────────────────────
_run_logs = []
if not run_button:
    _c = st.session_state["forecast_cache"]
    forecast_year_df        = _c["forecast_year_df"]
    initial_forecast_df     = _c.get("initial_forecast_df", forecast_year_df)
    prev_year_df            = _c.get("prev_year_df")
    prev_initial_df         = _c.get("prev_initial_df")
    comparison_df           = _c["comparison_df"]
    has_actual              = _c["has_actual"]
    actual_in_forecast_year = _c["actual_in_forecast_year"]
    sales_df                = _c["sales_df"]
    historical_weather      = _c["historical_weather"]
    full_weather            = _c.get("full_weather", historical_weather)
    forecast                = _c["forecast"]
    holidays_df             = _c["holidays_df"]
    closed_info             = _c["closed_info"]
    corrected_months        = _c["corrected_months"]
else:
    corrected_months = []

    # ─── データ読み込み ─────────────────────────────────────────────
    with st.spinner("データを読み込んでいます..."):
        try:
            if data_source == "Google スプレッドシート":
                if not spreadsheet_id:
                    st.error("スプレッドシート ID を入力してください。")
                    st.stop()
                if layout_type == "縦（日付と売上が列）":
                    sales_df = load_from_google_sheets(
                        spreadsheet_id=spreadsheet_id,
                        credentials_path=cred_path,
                        sheet_name=sheet_name or None,
                        date_col=date_col_idx,
                        sales_col=sales_col_idx,
                        header_row=header_row,
                    )
                else:
                    sales_df = load_from_google_sheets_horizontal(
                        spreadsheet_id=spreadsheet_id,
                        credentials_path=cred_path,
                        sheet_name=sheet_name or None,
                        date_row=date_row_idx,
                        sales_row=sales_row_idx,
                        start_col=start_col_idx,
                    )
            elif data_source == "CSV ファイル":
                if uploaded_file is None:
                    st.error("CSV ファイルをアップロードしてください。")
                    st.stop()
                sales_df = load_from_csv(uploaded_file, date_col=date_col_name, sales_col=sales_col_name)
            else:
                sales_df = generate_sample_data(years=3)
                _run_logs.append("サンプルデータ（過去3年分）")

            total_days = len(sales_df)
            closed_days = (sales_df["y"] == 0).sum()
            open_days = total_days - closed_days
            _run_logs.append(
                f"売上 {total_days}日分（{sales_df['ds'].min().date()} 〜 {sales_df['ds'].max().date()}）"
                f" ／ 営業{open_days}日・休業{closed_days}日"
            )

            baseline_tbl = get_monthly_baseline_table(sales_df, base_year)
            if not baseline_tbl.empty:
                st.sidebar.markdown(f"**{base_year}年 月次実績（参考）**")
                disp = baseline_tbl.copy()
                disp = disp.rename(columns={
                    "月次合計": "売上",
                    "日平均": "営業日売上平均",
                })
                disp["売上"] = disp["売上"].map(lambda x: f"¥{x:,.0f}")
                disp["営業日売上平均"] = disp["営業日売上平均"].map(lambda x: f"¥{x:,.0f}")
                st.sidebar.dataframe(disp.set_index("月"), use_container_width=True)

        except Exception as e:
            st.error(f"データ読み込みエラー: {e}")
            st.stop()

    # ─── 休業日パターン分析 ─────────────────────────────────────────
    closed_info = detect_closed_days(sales_df)
    if closed_info["closed_weekdays"]:
        dow_labels = {0: "月", 1: "火", 2: "水", 3: "木", 4: "金", 5: "土", 6: "日"}
        closed_names = "・".join(dow_labels[d] for d in sorted(closed_info["closed_weekdays"]))
        _run_logs.append(f"定休日: {closed_names}曜日")

    # ─── 天候データ取得 ─────────────────────────────────────────────
    with st.spinner("天候データを取得しています..."):
        try:
            hist_start = sales_df["ds"].min().date()
            hist_end = min(sales_df["ds"].max().date(), date.today() - timedelta(days=2))

            historical_weather = fetch_historical_weather(lat, lon, hist_start, hist_end)

            # 予測データは翌期末（対象年+1の10月末）まで1年分先行して生成する
            forecast_end = date(forecast_year + 1, 10, 31)
            forecast_weather_near = fetch_forecast_weather(lat, lon, days=16)
            near_end = forecast_weather_near["ds"].max().date()

            if near_end < forecast_end:
                far_dates = pd.date_range(
                    start=near_end + timedelta(days=1),
                    end=forecast_end,
                    freq="D",
                )
                far_weather = estimate_future_weather_from_history(historical_weather, far_dates)
                all_future_weather = pd.concat([forecast_weather_near, far_weather], ignore_index=True)
            else:
                all_future_weather = forecast_weather_near

            full_weather = pd.concat([historical_weather, all_future_weather], ignore_index=True)
            full_weather = full_weather.drop_duplicates(subset=["ds"]).sort_values("ds").reset_index(drop=True)

            _run_logs.append(f"天候: {location_name} 取得完了")
        except Exception as e:
            _run_logs.append(f"天候データ取得失敗（なしで予測）")
            full_weather = pd.DataFrame(columns=["ds", "temp_avg", "is_rain", "is_snow", "precipitation"])
            historical_weather = full_weather.copy()

    # ─── Google Trends 取得 ──────────────────────────────────────────
    historical_trends = pd.DataFrame()
    future_trends_df = pd.DataFrame()
    with st.spinner("Google Trends（館山 検索量）を取得しています..."):
        try:
            trends_start = sales_df["ds"].min().date()
            trends_end = date.today()
            historical_trends = fetch_google_trends(start_date=trends_start, end_date=trends_end)
            future_dates_trends = pd.date_range(
                start=pd.Timestamp(trends_end),
                end=date(forecast_year + 1, 10, 31),
                freq="D",
            )
            future_trends_df = estimate_future_trends(historical_trends, future_dates_trends)
            full_trends = pd.concat([historical_trends, future_trends_df], ignore_index=True)
            full_trends = full_trends.drop_duplicates(subset=["ds"]).sort_values("ds").reset_index(drop=True)
            _run_logs.append(f"Trends: {len(historical_trends)}日分")
        except Exception as e:
            _run_logs.append("Trends取得失敗（なしで予測）")
            full_trends = pd.DataFrame(columns=["ds", "trends_index"])

    # ─── 特徴量エンジニアリング & モデル学習 ─────────────────────────
    with st.spinner("予測モデルを学習しています..."):
        try:
            feature_df = build_features(sales_df, full_weather, trends_df=full_trends)
            holidays_df = build_prophet_holidays(through_year=forecast_year + 1)
            model, use_logistic, _cap, _floor = train_model(
                feature_df, holidays_df,
                changepoint_prior_scale=changepoint_prior,
                sales_cap=sales_cap if use_sales_cap else None,
                sales_floor=sales_floor if use_sales_cap else None,
            )
            _run_logs.append("学習完了")
        except Exception as e:
            st.error(f"モデル学習エラー: {e}")
            st.stop()

    # ─── 予測実行 ───────────────────────────────────────────────────
    with st.spinner("予測を計算しています..."):
        last_training_date = feature_df["ds"].max().date()
        # 翌期末（対象年+1の10月末）まで予測する
        periods = (date(forecast_year + 1, 10, 31) - last_training_date).days + 1
        periods = max(periods, 1)

        future_df = make_future_df(
            model, full_weather, periods=periods,
            use_logistic=use_logistic,
            sales_cap=_cap,
            sales_floor=_floor,
            future_trends_df=full_trends,
        )
        forecast = model.predict(future_df)

        today_date = date.today()
        past_closed_dates = {d for d in closed_info["closed_dates"] if d < today_date}
        closed_info_for_forecast = {
            "closed_weekdays": set(),
            "closed_dates": past_closed_dates,
        }
        forecast = apply_closed_days(forecast, closed_info_for_forecast)

        def _build_adjusted_year(fy: int):
            """1年分（1〜12月）の予測に月次・曜日・お盆・下限補正を適用して返す。
            返り値: (表示用df, 当初予測df, 補正ログ)。
            期表示（前年11月〜対象年10月）のため前年に対しても呼ばれる。"""
            notes = []
            ydf = forecast[forecast["ds"].dt.year == fy].copy()

            # Prophetが学習データに含まれない定休日等を補完：全365日を確保する
            all_year_dates = pd.DataFrame({
                "ds": pd.date_range(start=f"{fy}-01-01", end=f"{fy}-12-31", freq="D")
            })
            ydf = all_year_dates.merge(ydf, on="ds", how="left")
            ydf["is_closed"] = ydf["is_closed"].fillna(1).astype(int)
            for col in ["yhat", "yhat_lower", "yhat_upper"]:
                ydf[col] = ydf[col].fillna(0)

            # 祝日フラグは全365日が揃ってから付与（補完行の祝日数え漏れを防ぐ）
            ydf = add_holiday_features(ydf)

            # 実績データを月次補正に反映（本日以前のみ。将来入力済みデータを除外）
            actual_y = sales_df[
                (sales_df["ds"].dt.year == fy) &
                (sales_df["y"] > 0) &
                (sales_df["ds"].dt.date < today_date)
            ].copy()
            # 当年なら今月、過去年なら全月（13）、未来年なら補正なし（0）
            if today_date.year == fy:
                current_month_num = today_date.month
            elif fy < today_date.year:
                current_month_num = 13
            else:
                current_month_num = 0

            # ── 当初予測（比較タブ専用）: 実績で上書きしない純粋なモデル予測 ──
            original_targets = {
                m: manual_monthly_avg.get(m, 35000) * (1 + growth_rate)
                for m in range(1, 13)
            }
            init_df = adjust_by_manual_monthly_avg(
                ydf.copy(), original_targets, growth_rate=0.0
            )
            init_df, _, _ = apply_weekday_weekend_correction(
                init_df, sales_df, holidays_df, fy
            )
            if obon_multiplier > 1.0:
                init_df = apply_obon_boost(init_df, obon_multiplier=obon_multiplier)
            init_df = apply_min_daily_floor(
                init_df,
                min_monthly_avg=float(min_monthly_avg),
                min_annual_avg=float(min_annual_avg),
            )

            # ── 表示用予測: 実績月は実績平均で補正（炊飯量・日次表示用） ──
            effective_targets = {}
            for month in range(1, 13):
                month_actual = actual_y[actual_y["ds"].dt.month == month]
                if month < current_month_num and len(month_actual) >= 15:
                    effective_targets[month] = float(month_actual["y"].mean())
                    notes.append(f"{fy}年{month}月")
                else:
                    effective_targets[month] = manual_monthly_avg.get(month, 35000) * (1 + growth_rate)

            ydf = adjust_by_manual_monthly_avg(
                ydf, effective_targets, growth_rate=0.0
            )

            # 当月（部分実績）: 実績/予測の比率で残りの日を補正
            if 1 <= current_month_num <= 12:
                cur_actual = actual_y[actual_y["ds"].dt.month == current_month_num]
                if len(cur_actual) >= 3:
                    pred_on_actual = ydf[
                        ydf["ds"].isin(cur_actual["ds"].values) &
                        (ydf["is_closed"] == 0)
                    ]
                    if len(pred_on_actual) > 0 and pred_on_actual["yhat"].mean() > 0:
                        ratio = float(cur_actual["y"].mean()) / float(pred_on_actual["yhat"].mean())
                        remaining_mask = (
                            (ydf["ds"].dt.month == current_month_num) &
                            (~ydf["ds"].isin(cur_actual["ds"].values)) &
                            (ydf["is_closed"] == 0)
                        )
                        for col in ["yhat", "yhat_lower", "yhat_upper"]:
                            if col in ydf.columns:
                                ydf.loc[remaining_mask, col] = (
                                    ydf.loc[remaining_mask, col] * ratio
                                ).clip(lower=0)
                        notes.append(f"{fy}年{current_month_num}月（実績比率補正）")

            # 土日祝 vs 平日の乖離補正（実績から自動計算・月次合計は維持）
            ydf, wh_factor, wd_factor = apply_weekday_weekend_correction(
                ydf, sales_df, holidays_df, fy
            )
            if wh_factor is not None and fy == forecast_year:
                notes.append(
                    f"土日祝補正 ×{wh_factor:.2f} / 平日補正 ×{wd_factor:.2f}"
                )

            if obon_multiplier > 1.0:
                ydf = apply_obon_boost(ydf, obon_multiplier=obon_multiplier)

            ydf = apply_min_daily_floor(
                ydf,
                min_monthly_avg=float(min_monthly_avg),
                min_annual_avg=float(min_annual_avg),
            )
            return ydf, init_df, notes

        # 対象年と前年（期表示: 前年11月〜対象年10月に必要）の2年分を作る
        forecast_year_df, initial_forecast_df, _notes_main = _build_adjusted_year(forecast_year)
        prev_year_df, prev_initial_df, _notes_prev = _build_adjusted_year(forecast_year - 1)
        # 前年分のログは期表示に入る11・12月のみ残す
        corrected_months.extend(
            n for n in _notes_prev
            if n.endswith("年11月") or n.endswith("年12月") or "11月（" in n or "12月（" in n
        )
        corrected_months.extend(_notes_main)

    # ─── 予測 vs 実績の結合（比較用）───────────────────────────────
    actual_in_forecast_year = sales_df[
        (sales_df["ds"].dt.year == forecast_year) &
        (sales_df["y"] > 0) &
        (sales_df["ds"].dt.date < today_date)
    ].copy()
    has_actual = len(actual_in_forecast_year) > 0

    if has_actual:
        # 比較タブでは「当初予測」vs「実績」を見せる（実績補正後の予測は使わない）
        comparison_df = initial_forecast_df[["ds", "yhat", "yhat_lower", "yhat_upper"]].merge(
            actual_in_forecast_year.rename(columns={"y": "actual"}),
            on="ds", how="left",
        )
        comparison_df["error"] = comparison_df["yhat"] - comparison_df["actual"]
        comparison_df["error_pct"] = (comparison_df["error"] / comparison_df["actual"] * 100).round(1)
    else:
        comparison_df = pd.DataFrame()

    # ─── キャッシュ保存 ─────────────────────────────────────────────
    st.session_state["forecast_cache"] = {
        "forecast_year_df":        forecast_year_df,
        "initial_forecast_df":     initial_forecast_df,
        "prev_year_df":            prev_year_df,
        "prev_initial_df":         prev_initial_df,
        "comparison_df":           comparison_df,
        "has_actual":              has_actual,
        "actual_in_forecast_year": actual_in_forecast_year,
        "sales_df":                sales_df,
        "historical_weather":      historical_weather,
        "full_weather":            full_weather,
        "forecast":                forecast,
        "holidays_df":             holidays_df,
        "closed_info":             closed_info,
        "corrected_months":        corrected_months,
    }


_status_parts = list(_run_logs)
if corrected_months:
    _status_parts.append(f"実績反映: {', '.join(corrected_months)}")
if _status_parts:
    st.markdown(
        "<div style='font-size:0.78em;color:#888;line-height:1.8;padding:2px 0'>"
        + "　／　".join(_status_parts)
        + "</div>",
        unsafe_allow_html=True,
    )

# ─── 表示期間の切り替え（期 / 暦年）────────────────────────────────
# 漆原商店の会計年度は 11月〜10月（例: 2027年10月期 = 2026/11〜2027/10）
# ボタン自体は「直近2週間の予測・炊飯計画」の表の下に描画する。
# 値はページ上部の計算にも必要なので、ここでは session_state から先に読む。
_fiscal_ready = prev_year_df is not None
_fy_opt = f"🗓️ 期表示（{forecast_year - 1}年11月〜{forecast_year}年10月）"
_cy_opt = f"📅 暦年表示（{forecast_year}年1〜12月）"
if st.session_state.get("period_view_mode") not in (_fy_opt, _cy_opt):
    st.session_state["period_view_mode"] = _fy_opt  # 初回・対象年変更時は期表示
fiscal_mode = (st.session_state["period_view_mode"] != _cy_opt)

if fiscal_mode and not _fiscal_ready:
    st.info("期表示（11月〜10月）には再計算が必要です。左の「🔮 予測を実行」を一度押してください。それまでは暦年表示でお見せします。")
    fiscal_mode = False

if fiscal_mode:
    view_start = date(forecast_year - 1, 11, 1)
    view_end = date(forecast_year, 10, 31)
    view_label = f"{forecast_year}年10月期（{forecast_year - 1}/11〜{forecast_year}/10）"
    _view_prev_name = f"前期実績（{forecast_year - 2}/11〜{forecast_year - 1}/10）"
    view_df = pd.concat([prev_year_df, forecast_year_df], ignore_index=True)
    view_initial_df = pd.concat([prev_initial_df, initial_forecast_df], ignore_index=True)
else:
    view_start = date(forecast_year, 1, 1)
    view_end = date(forecast_year, 12, 31)
    view_label = f"{forecast_year}年"
    _view_prev_name = f"{base_year}年実績"
    view_df = forecast_year_df
    view_initial_df = initial_forecast_df

view_df = view_df[
    (view_df["ds"].dt.date >= view_start) & (view_df["ds"].dt.date <= view_end)
].sort_values("ds").reset_index(drop=True).copy()
view_initial_df = view_initial_df[
    (view_initial_df["ds"].dt.date >= view_start) & (view_initial_df["ds"].dt.date <= view_end)
].sort_values("ds").reset_index(drop=True).copy()

# 月キー（yyyymm）: 期をまたいでも時系列順に月を扱えるようにする
view_df["_mkey"] = view_df["ds"].dt.year * 100 + view_df["ds"].dt.month
view_initial_df["_mkey"] = view_initial_df["ds"].dt.year * 100 + view_initial_df["ds"].dt.month
_view_mkeys = sorted(view_df["_mkey"].unique())

def _mlabel(mkey: int) -> str:
    """月キー→表示ラベル。期表示は「26/11」形式、暦年表示は「11月」形式。"""
    y, m = divmod(int(mkey), 100)
    return f"{str(y)[2:]}/{m}" if fiscal_mode else f"{m}月"

# ─── 直近2週間の炊飯計画 ─────────────────────────────────────────
st.markdown("---")

# ─── 傾向サマリー（今日・明日 / 1週間 / 今月）─────────────────────
_adv_ico, _adv_txt = st.columns([1, 11])
with _adv_ico:
    if os.path.exists(_logo_path):
        st.image(_logo_path, width=52)
with _adv_txt:
    st.markdown("<h3 style='margin:0'>Kichi<span style='font-size:0.55em;vertical-align:middle'>くん</span>からのアドバイス</h3>", unsafe_allow_html=True)

def _sales_level(yhat: float) -> str:
    if yhat >= 40_000:
        return "忙しい一日になりそう"
    elif yhat >= 35_000:
        return "やや忙しい一日になりそう"
    elif yhat >= 30_000:
        return "まずまず忙しい一日になりそう"
    else:
        return "来店は少なめになりそう"

def _dow_label(ds) -> str:
    dow_map_s = {"Monday": "月", "Tuesday": "火", "Wednesday": "水", "Thursday": "木",
                 "Friday": "金", "Saturday": "土", "Sunday": "日"}
    return dow_map_s.get(ds.day_name(), "")

def _morning_rice_logic(lo: int) -> int:
    if lo < 15:
        return 10
    elif lo < 17:
        return 12
    elif lo < 18:
        return 14
    else:
        return 16

def _go_from_sales(sales_yen: float, month: int = None) -> float:
    """売上→適正炊飯量(合・小数)。ご飯もの実需＋茶漬けパック補充分。
    month で季節性を反映（月別キャリブレーション: 6月/7月実績、未知月は平均）"""
    return optimal_cook_go(
        fresh_go_demand_from_sales(sales_yen, month),
        chazuke_servings_from_sales(sales_yen, month),
        round_up=False,
    )

def _rice_lo_hi(yhat, yhat_lower, yhat_upper, month: int = None) -> tuple:
    """予測売上の幅から炊飯量の下限・上限(合)を推定"""
    lo = round(_go_from_sales((yhat + yhat_lower) / 2, month))
    hi = round(_go_from_sales((yhat_lower + yhat_upper) / 2, month))
    return lo, hi

def _rice_summary(yhat, yhat_lower, yhat_upper, month: int = None) -> tuple:
    lo, hi = _rice_lo_hi(yhat, yhat_lower, yhat_upper, month)
    morning = _morning_rice_logic(lo)
    add_lo = max(lo - morning, 0)
    add_hi = max(hi - morning, 0)
    if add_lo == 0 and add_hi == 0:
        add_str = "0合"
    elif add_lo >= add_hi:
        add_str = f"{add_lo}合"
    else:
        add_str = f"{add_lo}合〜{add_hi}合"
    packs = chazuke_servings_from_sales(yhat, month)  # 茶漬け=パック消費見込み(食)
    return morning, add_str, packs

def _weather_for(target_date) -> dict:
    """full_weather から指定日の天候情報を取得。なければ空dict。"""
    if full_weather is None or len(full_weather) == 0:
        return {}
    mask = full_weather["ds"].dt.date == target_date
    sub = full_weather[mask]
    return sub.iloc[0].to_dict() if len(sub) > 0 else {}

def _weather_notes_day(target_date) -> list:
    """1日分の天候変動要素を文言リストで返す"""
    w = _weather_for(target_date)
    notes = []
    temp = w.get("temp_avg")
    is_rain = w.get("is_rain", 0)
    is_snow = w.get("is_snow", 0)
    if is_snow:
        notes.append("雪の予報があります")
    elif is_rain:
        notes.append("雨が降る予報があります")
    if temp is not None:
        if temp >= 30:
            notes.append(f"気温が高く（{temp:.0f}℃前後）、暑くなりそうです")
        elif temp >= 26:
            notes.append(f"暑くなる見込みです（{temp:.0f}℃前後）")
        elif temp <= 5:
            notes.append(f"かなり冷え込む予報です（{temp:.0f}℃前後）")
        elif temp <= 10:
            notes.append(f"寒い一日になりそうです（{temp:.0f}℃前後）")
    return notes

def _day_summary_text(row_data) -> str:
    if row_data is None:
        return "データなし"
    ds = row_data["ds"]
    is_closed = row_data.get("is_closed", 0) == 1
    dow = _dow_label(ds)
    date_label = f"{ds.month}/{ds.day}（{dow}）"
    is_holiday = row_data.get("is_holiday", 0) == 1

    if is_closed:
        return f"**{date_label}** ─ 定休日です。"

    yhat = row_data["yhat"]
    yhat_lower = row_data.get("yhat_lower", yhat)
    yhat_upper = row_data.get("yhat_upper", yhat)
    level = _sales_level(yhat)
    morning, add_str, packs = _rice_summary(yhat, yhat_lower, yhat_upper, ds.month)

    # 曜日・祝日のリード文
    if is_holiday:
        lead = "祝日なので、"
    elif dow == "土":
        lead = "土曜日なので、"
    elif dow == "日":
        lead = "日曜日なので、"
    elif dow == "月":
        lead = "月曜日なので、"
    elif dow == "金":
        lead = "金曜日なので、"
    else:
        lead = "平日なので、"

    tags = []
    if is_holiday:
        tags.append("🎌 祝日")
    if dow in ("土", "日"):
        tags.append("週末")
    tag_str = "　" + "・".join(tags) if tags else ""

    weather_notes = _weather_notes_day(ds.date())
    weather_str = ("　" + "、".join(weather_notes) + "。") if weather_notes else ""

    # 売上予測に応じたアドバイス
    if yhat >= 40_000:
        sales_advice = "開店前に惣菜皿を多めに準備しておきましょう。"
    elif yhat < 25_000:
        sales_advice = "手が空いたら、厨房内やフロアなどの清掃もできる範囲でお願いします。"
    elif yhat < 30_000:
        sales_advice = "週末に向けた仕込みを頑張ってください。"
    else:
        sales_advice = ""

    advice_str = f"\n\n💬 {lead}{sales_advice}" if sales_advice else ""

    return (
        f"**{date_label}{tag_str}** ─ {level}です。{weather_str}\n\n"
        f"売上目安 **¥{yhat:,.0f}**（¥{yhat_lower:,.0f}〜¥{yhat_upper:,.0f}）\n\n"
        f"炊飯：朝イチ **{morning}合**　追加 **{add_str}**　茶漬けパック使用 **約{packs:.0f}個**"
        f"{advice_str}"
    )

_today_s = date.today()
_tomorrow_s = _today_s + timedelta(days=1)
# 表示期間に本日が含まれない場合（例: 来期・過年度の表示）は運用パネルを省略
_is_future_view = not (view_start <= _today_s <= view_end)

def _get_row(target_date):
    mask = view_df["ds"].dt.date == target_date
    sub = view_df[mask]
    return sub.iloc[0].to_dict() if len(sub) > 0 else None

# 今日・明日
_today_row = _get_row(_today_s)
_tomorrow_row = _get_row(_tomorrow_s)

# 1週間（今日〜6日後）
_wk_end = _today_s + timedelta(days=6)
_wk_df = view_df[
    (view_df["ds"].dt.date >= _today_s) &
    (view_df["ds"].dt.date <= _wk_end)
].copy()
_wk_open = _wk_df[_wk_df["is_closed"] == 0] if "is_closed" in _wk_df.columns else _wk_df[_wk_df["yhat"] > 0]
_wk_closed_cnt = len(_wk_df) - len(_wk_open)

def _week_summary_text() -> str:
    if len(_wk_open) == 0:
        return "この1週間は全日休業の見込みです。"

    peak_row = _wk_open.loc[_wk_open["yhat"].idxmax()]
    quiet_row = _wk_open.loc[_wk_open["yhat"].idxmin()]
    peak_label = f"{peak_row['ds'].month}/{peak_row['ds'].day}（{_dow_label(peak_row['ds'])}）"
    quiet_label = f"{quiet_row['ds'].month}/{quiet_row['ds'].day}（{_dow_label(quiet_row['ds'])}）"
    closed_note = f"　休業日 {_wk_closed_cnt}日含む" if _wk_closed_cnt > 0 else ""

    # 祝日
    holiday_days = _wk_open[_wk_open.get("is_holiday", pd.Series(0, index=_wk_open.index)).fillna(0) == 1] if "is_holiday" in _wk_open.columns else pd.DataFrame()
    holiday_note = ""
    if len(holiday_days) > 0:
        h_labels = "・".join(
            f"{r['ds'].month}/{r['ds'].day}（{_dow_label(r['ds'])}）"
            for _, r in holiday_days.iterrows()
        )
        holiday_note = f"\n\n🎌 祝日あり：{h_labels}"

    # 天候：雨日・暑い日
    rain_days, hot_days, cold_days = [], [], []
    for d in pd.date_range(_today_s, _wk_end, freq="D"):
        w = _weather_for(d.date())
        if not w:
            continue
        if w.get("is_snow") or w.get("is_rain"):
            rain_days.append(f"{d.month}/{d.day}（{_dow_label(d)}）")
        temp = w.get("temp_avg")
        if temp is not None:
            if temp >= 28:
                hot_days.append(f"{d.month}/{d.day}（{_dow_label(d)}）")
            elif temp <= 8:
                cold_days.append(f"{d.month}/{d.day}（{_dow_label(d)}）")

    weather_parts = []
    if rain_days:
        weather_parts.append(f"☔ 雨が降る予報：{' '.join(rain_days)}")
    if hot_days:
        weather_parts.append(f"🌡️ 暑くなりそうな日：{' '.join(hot_days)}")
    if cold_days:
        weather_parts.append(f"🧊 冷え込みそうな日：{' '.join(cold_days)}")
    weather_note = ("\n\n" + "\n\n".join(weather_parts)) if weather_parts else ""

    lines = [
        f"**{_today_s.month}/{_today_s.day}〜{_wk_end.month}/{_wk_end.day}**{closed_note}",
        "",
        f"最も忙しくなりそうな日：**{peak_label}**（¥{peak_row['yhat']:,.0f}前後）",
        f"比較的落ち着きそうな日：**{quiet_label}**（¥{quiet_row['yhat']:,.0f}前後）",
    ]
    return "\n\n".join(lines) + holiday_note + weather_note

# 今月
_cur_month = _today_s.month
_month_df = view_df[view_df["ds"].dt.month == _cur_month].copy()
_month_open = _month_df[_month_df["is_closed"] == 0] if "is_closed" in _month_df.columns else _month_df[_month_df["yhat"] > 0]
_month_remaining_open = view_df[
    (view_df["ds"].dt.date >= _today_s) &
    (view_df["ds"].dt.month == _cur_month) &
    (view_df["is_closed"] == 0 if "is_closed" in view_df.columns else view_df["yhat"] > 0)
]

def _month_summary_text() -> str:
    if len(_month_open) == 0:
        return f"{_cur_month}月のデータがありません。"

    avg = _month_open["yhat"].mean()
    target = manual_monthly_avg.get(_cur_month, 35_000) * (1 + growth_rate)
    gap = avg - target
    if gap >= 2_000:
        vs_target = f"目標より **¥{gap:,.0f} 上回る** 水準"
    elif gap <= -2_000:
        vs_target = f"目標より **¥{abs(gap):,.0f} 下回る** 水準"
    else:
        vs_target = "目標とほぼ同水準"

    # 残り営業日数
    remain_days = len(_month_remaining_open)

    # 残りの祝日
    if "is_holiday" in _month_remaining_open.columns:
        remain_holidays = _month_remaining_open[_month_remaining_open["is_holiday"] == 1]
        if len(remain_holidays) > 0:
            h_labels = "・".join(
                f"{r['ds'].month}/{r['ds'].day}（{_dow_label(r['ds'])}）"
                for _, r in remain_holidays.iterrows()
            )
            holiday_note = f"\n\n🎌 今月の残り祝日：{h_labels}"
        else:
            holiday_note = ""
    else:
        holiday_note = ""

    # 残り期間の天候傾向
    remain_dates = pd.date_range(_today_s, date(_today_s.year, _cur_month,
        pd.Timestamp(_today_s.year, _cur_month, 1).days_in_month), freq="D")
    rain_cnt = sum(1 for d in remain_dates if _weather_for(d.date()).get("is_rain") or _weather_for(d.date()).get("is_snow"))
    hot_cnt  = sum(1 for d in remain_dates if (_weather_for(d.date()).get("temp_avg") or 0) >= 28)
    cold_cnt = sum(1 for d in remain_dates if 0 < (_weather_for(d.date()).get("temp_avg") or 99) <= 8)

    weather_parts = []
    if rain_cnt >= 3:
        weather_parts.append(f"☔ 雨天が多い見込みです（残り{rain_cnt}日程度）")
    elif rain_cnt >= 1:
        weather_parts.append(f"☔ 雨が降る日が{rain_cnt}日ほどある見込みです")
    if hot_cnt >= 5:
        weather_parts.append(f"🌡️ 暑い日が続く見込みです（残り{hot_cnt}日程度）")
    elif hot_cnt >= 1:
        weather_parts.append(f"🌡️ 暑くなる日が{hot_cnt}日ほどある見込みです")
    if cold_cnt >= 1:
        weather_parts.append(f"🧊 冷え込む日が{cold_cnt}日ほどある見込みです")
    weather_note = ("\n\n" + "\n\n".join(weather_parts)) if weather_parts else ""

    # 最も忙しい週
    if len(_month_remaining_open) > 0:
        _rem2 = _month_remaining_open.copy()
        _rem2["week"] = _rem2["ds"].dt.isocalendar().week
        week_totals = _rem2.groupby("week")["yhat"].sum()
        if len(week_totals) > 0:
            busy_week_num = week_totals.idxmax()
            busy_days = _rem2[_rem2["week"] == busy_week_num]["ds"]
            if len(busy_days) > 0:
                w_start = busy_days.min()
                w_end = busy_days.max()
                busy_note = f"\n\n特に忙しくなりそうな週：**{w_start.month}/{w_start.day}〜{w_end.month}/{w_end.day}** 頃"
            else:
                busy_note = ""
        else:
            busy_note = ""
    else:
        busy_note = ""

    if _is_future_view and len(_month_df) > 0:
        _month_label = f"{_month_df['ds'].iloc[0].year}年{_cur_month}月"
    else:
        _month_label = f"{_cur_month}月"
    _days_label = f"営業 {remain_days}日" if _is_future_view else f"残り営業 {remain_days}日"
    lines = [
        f"**{_month_label}** の見通し（{_days_label}）",
        "",
        f"1日平均：**¥{avg:,.0f}**　{vs_target}",
    ]
    return "\n\n".join(lines) + busy_note + holiday_note + weather_note

_col_today, _col_week, _col_month = st.columns(3)

with _col_today:
    st.markdown("##### 📅 今日・明日")
    if _is_future_view:
        st.info(f"表示期間（{view_label}）に本日が含まれないため、今日・明日の表示はありません。")
    else:
        st.markdown(_day_summary_text(_today_row))
        st.markdown("---")
        st.markdown(_day_summary_text(_tomorrow_row))

with _col_week:
    st.markdown("##### 📈 この1週間")
    if _is_future_view:
        st.info(f"表示期間（{view_label}）に本日が含まれないため、直近1週間の表示はありません。")
    else:
        st.markdown(_week_summary_text())

with _col_month:
    if _is_future_view and len(_month_df) > 0:
        _month_head = f"{_month_df['ds'].iloc[0].year}年{_cur_month}月の見通し"
    else:
        _month_head = f"{_cur_month}月の見通し"
    st.markdown(f"##### 🗓️ {_month_head}")
    st.markdown(_month_summary_text())

st.markdown("---")
st.subheader("📆 直近2週間の予測・炊飯計画")

def _morning_rice_2wk(lo: int) -> int:
    return _morning_rice_logic(lo)

_sales_by_date_2wk = dict(zip(sales_df["ds"].dt.date, sales_df["y"]))

def _last_year_same_dow(target_date) -> tuple:
    """364日前（=52週前・同曜日）の実績売上。(表示文字列, 参照日) を返す。"""
    ly = target_date - timedelta(days=364)
    v = _sales_by_date_2wk.get(ly)
    if v is None:
        return "―", ly
    if v == 0:
        return "休業", ly
    return f"¥{v:,.0f}", ly

def _build_2wk_row(r, is_closed_series):
    closed = is_closed_series[r.name] == 1
    dow_map_2wk = {"Monday": "月", "Tuesday": "火", "Wednesday": "水", "Thursday": "木",
                   "Friday": "金", "Saturday": "土", "Sunday": "日"}
    date_str = r["ds"].strftime("%m/%d")
    dow_str = r["ds"].day_name()
    dow_ja = dow_map_2wk.get(dow_str, dow_str)
    ly_sales, ly_date = _last_year_same_dow(r["ds"].date())

    # 天候・気温
    w = _weather_for(r["ds"].date())
    if not w:
        weather_label = "―"
        temp_str = "―"
        temp_hot = False
    else:
        code = w.get("weather_code")
        if w.get("is_snow"):
            weather_label = "雪"
        elif code is not None and pd.notna(code) and 95 <= int(code) <= 99:
            weather_label = "雷"
        elif w.get("is_rain"):
            weather_label = "雨"
        elif code is not None and pd.notna(code) and 45 <= int(code) <= 48:
            weather_label = "霧"
        elif code is not None and pd.notna(code) and int(code) == 3:
            weather_label = "曇"
        else:
            weather_label = "晴"
        # 見出しは「最高気温」なので temp_max を使う（予報16日超の推定期間は temp_avg で代用）
        temp_val = w.get("temp_max")
        if temp_val is None or pd.isna(temp_val):
            temp_val = w.get("temp_avg")
        valid_temp = temp_val is not None and pd.notna(temp_val)
        temp_str = f"{temp_val:.0f}℃" if valid_temp else "―"
        temp_hot = bool(valid_temp and temp_val > 30)

    if closed:
        return {
            "date_str": date_str, "dow": dow_ja,
            "weather": weather_label, "temp": temp_str, "temp_hot": temp_hot,
            "ly_sales": ly_sales, "ly_date": ly_date,
            "sales": "休業日", "lower": "―", "upper": "―",
            "est": "―", "morning": "―", "add": "―", "packs": "―",
            "is_closed": True,
        }
    lo, hi = _rice_lo_hi(r["yhat"], r["yhat_lower"], r["yhat_upper"], r["ds"].month)
    est = f"{lo}合" if lo >= hi else f"{lo}合〜{hi}合"
    morning = _morning_rice_2wk(lo)
    add_lo = max(lo - morning, 0)
    add_hi = max(hi - morning, 0)
    if add_lo == 0 and add_hi == 0:
        add_str = "0合"
    elif add_lo >= add_hi:
        add_str = f"{add_lo}合"
    else:
        add_str = f"{add_lo}合〜{add_hi}合"
    packs = chazuke_servings_from_sales(r["yhat"], r["ds"].month)
    return {
        "date_str": date_str, "dow": dow_ja,
        "weather": weather_label, "temp": temp_str, "temp_hot": temp_hot,
        "ly_sales": ly_sales, "ly_date": ly_date,
        "sales": f"¥{r['yhat']:,.0f}",
        "lower": f"¥{r['yhat_lower']:,.0f}",
        "upper": f"¥{r['yhat_upper']:,.0f}",
        "est": est, "morning": f"{morning}合", "add": add_str,
        "packs": f"{packs:.0f}個",
        "is_closed": False,
    }

_today_2wk = date.today()
_end_2wk = _today_2wk + timedelta(days=13)
_2wk_df = view_df[
    (view_df["ds"].dt.date >= _today_2wk) &
    (view_df["ds"].dt.date <= _end_2wk)
].copy().reset_index(drop=True)

if len(_2wk_df) > 0:
    _is_closed_2wk = _2wk_df["is_closed"] if "is_closed" in _2wk_df.columns else (_2wk_df["yhat"] == 0).astype(int)
    _rows_2wk = [_build_2wk_row(r, _is_closed_2wk) for _, r in _2wk_df.iterrows()]

    # HTML テーブル生成
    _header = (
        "<thead><tr>"
        "<th>日付</th><th>曜日</th>"
        "<th>天候</th><th>最高気温</th>"
        "<th>昨年同曜日<br>売上</th>"
        "<th>予測売上</th><th>下限</th><th>上限</th>"
        "<th style='font-size:1.2em'>推定炊飯量</th>"
        "<th style='font-size:1.2em'>朝イチ</th>"
        "<th style='font-size:1.2em'>追加</th>"
        "<th>茶漬けパック<br>使用</th>"
        "</tr></thead>"
    )
    _body_rows = []
    for rw in _rows_2wk:
        dow_color = "#c0392b" if rw["dow"] in ("土", "日") else "#2c3e50"
        bg = "#f5f5f5" if rw["is_closed"] else "white"
        rice_style = "color:#e67e22;font-weight:bold;font-size:1.25em;text-align:center"
        closed_rice = "color:#aaa;text-align:center"
        if rw["is_closed"]:
            r_style = closed_rice
        else:
            r_style = rice_style
        temp_style = "color:red;font-weight:bold;text-align:center" if rw["temp_hot"] else "text-align:center"
        _body_rows.append(
            f"<tr style='background:{bg}'>"
            f"<td>{rw['date_str']}</td>"
            f"<td style='color:{dow_color};font-weight:bold'>{rw['dow']}</td>"
            f"<td style='text-align:center'>{rw['weather']}</td>"
            f"<td style='{temp_style}'>{rw['temp']}</td>"
            f"<td style='color:#555' title='{rw['ly_date'].strftime('%Y/%m/%d')}の実績'>{rw['ly_sales']}</td>"
            f"<td>{rw['sales']}</td>"
            f"<td style='color:#555'>{rw['lower']}</td>"
            f"<td style='color:#555'>{rw['upper']}</td>"
            f"<td style='{r_style}'>{rw['est']}</td>"
            f"<td style='{r_style}'>{rw['morning']}</td>"
            f"<td style='{r_style}'>{rw['add']}</td>"
            f"<td style='color:#2980b9;text-align:center'>{rw['packs']}</td>"
            f"</tr>"
        )
    _html_table = (
        "<style>"
        "table.forecast2wk {border-collapse:collapse;width:100%;font-size:0.95em}"
        "table.forecast2wk th {background:#34495e;color:white;padding:8px 12px;text-align:center}"
        "table.forecast2wk td {padding:7px 12px;border-bottom:1px solid #ddd;text-align:right}"
        "table.forecast2wk td:nth-child(1), table.forecast2wk td:nth-child(2), table.forecast2wk td:nth-child(3), table.forecast2wk td:nth-child(4) {text-align:center}"
        "</style>"
        f"<table class='forecast2wk'>{_header}<tbody>{''.join(_body_rows)}</tbody></table>"
    )
    st.markdown(_html_table, unsafe_allow_html=True)
elif _is_future_view:
    st.info(f"表示期間（{view_label}）に本日が含まれないため、直近2週間の表は表示されません（月次の計画ビューをご利用ください）。")
else:
    st.info("直近2週間のデータが見つかりません（予測年を確認してください）。")

# ─── 表示期間の切り替えボタン（期 / 暦年）──────────────────────────
st.caption("表示期間（グラフ・月次サマリーに反映）")
try:
    st.segmented_control(
        "表示期間", [_fy_opt, _cy_opt],
        key="period_view_mode", label_visibility="collapsed",
    )
except Exception:
    st.radio(
        "表示期間", [_fy_opt, _cy_opt], horizontal=True,
        key="period_view_mode", label_visibility="collapsed",
    )

st.markdown("---")

# ─── タブ表示 ────────────────────────────────────────────────────
tab1, tab2, tab3, tab4, tab5 = st.tabs(["📈 日次予測", "📅 月次サマリー", "🎯 予測 vs 実績", "🔍 要因分解", "📊 過去データ"])

with tab1:
    st.subheader(f"{view_label} 日次売上予測")

    # フィルター（予測実行直後・表示期間切替時は全月にリセット）
    _month_opts = ["全月"] + [_mlabel(mk) for mk in _view_mkeys]
    if run_button or st.session_state.get("month_filter_select") not in _month_opts:
        st.session_state["month_filter_select"] = "全月"
    col1, col2, col3 = st.columns(3)
    with col1:
        month_filter = st.selectbox(
            "月を選択",
            _month_opts,
            key="month_filter_select",
        )
    with col2:
        show_actual = st.checkbox("過去実績を重ねて表示", value=True)
    with col3:
        show_range = st.checkbox("信頼区間を表示", value=True)

    plot_df = view_df.copy()
    selected_mkey = None
    if month_filter != "全月":
        selected_mkey = _view_mkeys[_month_opts.index(month_filter) - 1]
        plot_df = plot_df[plot_df["_mkey"] == selected_mkey]

    fig = go.Figure()

    if show_actual:
        _today = date.today()
        actual_in_year = sales_df[
            (sales_df["ds"].dt.date >= view_start) &
            (sales_df["ds"].dt.date <= view_end) &
            (sales_df["y"] > 0) &
            (sales_df["ds"].dt.date < _today)
        ]
        if selected_mkey is not None:
            _act_mkey = actual_in_year["ds"].dt.year * 100 + actual_in_year["ds"].dt.month
            actual_in_year = actual_in_year[_act_mkey == selected_mkey]
        if len(actual_in_year) > 0:
            fig.add_trace(go.Scatter(
                x=actual_in_year["ds"], y=actual_in_year["y"],
                mode="markers", name="実績",
                marker=dict(color="royalblue", size=4),
            ))

    if show_range:
        fig.add_trace(go.Scatter(
            x=pd.concat([plot_df["ds"], plot_df["ds"][::-1]]),
            y=pd.concat([plot_df["yhat_upper"], plot_df["yhat_lower"][::-1]]),
            fill="toself", fillcolor="rgba(255,127,14,0.15)",
            line=dict(color="rgba(255,255,255,0)"),
            name="信頼区間", hoverinfo="skip",
        ))

    fig.add_trace(go.Scatter(
        x=plot_df["ds"], y=plot_df["yhat"],
        mode="lines", name="予測",
        line=dict(color="darkorange", width=2),
    ))

    # 祝日マーカー
    holidays_in_plot = plot_df[plot_df["is_holiday"] == 1]
    if len(holidays_in_plot) > 0:
        fig.add_trace(go.Scatter(
            x=holidays_in_plot["ds"], y=holidays_in_plot["yhat"],
            mode="markers", name="祝日",
            marker=dict(color="red", size=8, symbol="star"),
        ))

    # 地域イベントマーカー（花火大会・秋祭り・若潮マラソン）
    _event_names = {"花火大会", "秋祭り", "若潮マラソン"}
    events_in_plot = holidays_df[holidays_df["holiday"].isin(_event_names)].merge(
        plot_df[["ds", "yhat"]], on="ds", how="inner",
    )
    if len(events_in_plot) > 0:
        fig.add_trace(go.Scatter(
            x=events_in_plot["ds"], y=events_in_plot["yhat"],
            mode="markers", name="イベント",
            marker=dict(color="mediumpurple", size=10, symbol="diamond"),
            text=events_in_plot["holiday"],
            hovertemplate="%{text}<br>¥%{y:,.0f}<extra></extra>",
        ))

    # 月フィルター選択時はx軸範囲をその月に限定
    if selected_mkey is not None:
        import calendar
        _sel_y, _sel_m = divmod(int(selected_mkey), 100)
        last_day = calendar.monthrange(_sel_y, _sel_m)[1]
        xaxis_range = [
            f"{_sel_y}-{_sel_m:02d}-01",
            f"{_sel_y}-{_sel_m:02d}-{last_day:02d}",
        ]
        xaxis_cfg = dict(range=xaxis_range, type="date")
    else:
        xaxis_cfg = dict(
            rangeselector=dict(
                buttons=[
                    dict(count=1, label="1ヶ月", step="month", stepmode="backward"),
                    dict(count=3, label="3ヶ月", step="month", stepmode="backward"),
                    dict(count=6, label="6ヶ月", step="month", stepmode="backward"),
                    dict(step="all", label="全期間"),
                ],
                bgcolor="rgba(240,240,240,0.8)",
                activecolor="steelblue",
            ),
            rangeslider=dict(visible=True, thickness=0.02, bgcolor="rgba(220,220,220,0.3)"),
            type="date",
        )

    fig.update_layout(
        xaxis_title="日付",
        yaxis_title="売上（円）",
        yaxis_tickformat=",",
        yaxis_range=[0, 150_000],
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        height=520,
        xaxis=xaxis_cfg,
    )
    st.plotly_chart(fig, use_container_width=True)

    # ── 月次合計グラフ（日次グラフの直下）──
    st.markdown("**月次売上合計**")
    _open_mask_mq = (view_df["is_closed"] == 0) if "is_closed" in view_df.columns else (view_df["yhat"] > 0)
    _mq_open = view_df[_open_mask_mq]
    monthly_quick = _mq_open.groupby("_mkey")["yhat"].agg(
        合計="sum", 営業日平均="mean"
    ).reset_index()
    monthly_quick.columns = ["月", "合計", "営業日平均"]
    monthly_quick = monthly_quick.sort_values("月").reset_index(drop=True)
    x_labels = monthly_quick["月"].map(_mlabel)

    fig_mq = go.Figure()
    fig_mq.add_trace(go.Bar(
        x=x_labels,
        y=monthly_quick["合計"],
        name="月次合計",
        marker_color="steelblue",
        text=monthly_quick["合計"].map(lambda x: f"¥{x/10000:.0f}万"),
        textposition="outside",
        yaxis="y1",
    ))
    fig_mq.add_trace(go.Scatter(
        x=x_labels,
        y=monthly_quick["営業日平均"],
        name="営業日平均",
        mode="lines+markers",
        line=dict(color="darkorange", width=2),
        marker=dict(size=7),
        yaxis="y2",
    ))
    fig_mq.update_layout(
        yaxis=dict(
            title="月次合計（円）",
            tickformat=",",
            range=[0, monthly_quick["合計"].max() * 1.25],
        ),
        yaxis2=dict(
            title="営業日平均（円）",
            tickformat=",",
            overlaying="y",
            side="right",
            range=[0, monthly_quick["営業日平均"].max() * 1.25],
            showgrid=False,
        ),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        height=340,
        margin=dict(t=30, b=10),
        hovermode="x unified",
    )
    st.plotly_chart(fig_mq, use_container_width=True)

    # KPI カード（営業日ベースで集計）
    st.markdown("---")
    _open_mask_kpi = (view_df["is_closed"] == 0) if "is_closed" in view_df.columns else (view_df["yhat"] > 0)
    open_forecast = view_df[_open_mask_kpi]
    closed_forecast = view_df[~_open_mask_kpi]

    annual_avg = open_forecast["yhat"].mean() if len(open_forecast) > 0 else 0
    # 月次営業日平均の最低値
    monthly_open_avg = (
        open_forecast.groupby("_mkey")["yhat"].mean()
    )
    min_month_avg = monthly_open_avg.min() if len(monthly_open_avg) > 0 else 0
    min_month_label = _mlabel(monthly_open_avg.idxmin()) if len(monthly_open_avg) > 0 else ""

    _total_label = "期 予測売上合計" if fiscal_mode else "年間予測売上合計"
    _avg_label = "期 営業日平均" if fiscal_mode else "年間 営業日平均"
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        st.metric(_total_label, f"¥{open_forecast['yhat'].sum():,.0f}",
                  help=f"営業日{len(open_forecast)}日・休業日{len(closed_forecast)}日")
    with k2:
        floor_ok = "✅" if annual_avg >= min_annual_avg else "⚠️"
        st.metric(_avg_label, f"¥{annual_avg:,.0f}",
                  delta=f"{floor_ok} 下限¥{min_annual_avg:,}",
                  delta_color="off")
    with k3:
        floor_ok_m = "✅" if min_month_avg >= min_monthly_avg else "⚠️"
        st.metric(f"最低月平均（{min_month_label}）", f"¥{min_month_avg:,.0f}",
                  delta=f"{floor_ok_m} 下限¥{min_monthly_avg:,}",
                  delta_color="off")
    with k4:
        if len(open_forecast) > 0:
            best_day = open_forecast.loc[open_forecast["yhat"].idxmax()]
            st.metric("最高予測日", f"{best_day['ds'].strftime('%m/%d')} ¥{best_day['yhat']:,.0f}")

    # 詳細テーブル
    with st.expander("📋 日次データ一覧"):
        dow_map = {"Monday": "月", "Tuesday": "火", "Wednesday": "水", "Thursday": "木",
                   "Friday": "金", "Saturday": "土", "Sunday": "日"}
        _cols = ["ds", "yhat", "yhat_lower", "yhat_upper"]
        if "is_closed" in view_df.columns:
            _cols.append("is_closed")
        display_df = view_df[_cols].copy()
        display_df["曜日"] = display_df["ds"].dt.day_name().map(dow_map)
        display_df["日付"] = display_df["ds"].dt.strftime("%Y-%m-%d")
        is_closed_col = display_df["is_closed"] if "is_closed" in display_df.columns else (display_df["yhat"] == 0).astype(int)
        display_df["予測売上"] = display_df.apply(
            lambda r: "休業日" if is_closed_col[r.name] == 1 else f"¥{r['yhat']:,.0f}", axis=1
        )
        display_df["下限"] = display_df.apply(
            lambda r: "―" if is_closed_col[r.name] == 1 else f"¥{r['yhat_lower']:,.0f}", axis=1
        )
        display_df["上限"] = display_df.apply(
            lambda r: "―" if is_closed_col[r.name] == 1 else f"¥{r['yhat_upper']:,.0f}", axis=1
        )
        def _morning_rice(lo: int) -> int:
            return _morning_rice_logic(lo)

        def _rice_cols(r):
            closed = is_closed_col[r.name] == 1
            if closed:
                return pd.Series({"推定炊飯量": "―", "朝イチの炊飯量": "―", "追加の炊飯量": "―", "茶漬けパック使用": "―"})
            lo, hi = _rice_lo_hi(r["yhat"], r["yhat_lower"], r["yhat_upper"], r["ds"].month)
            est = f"{lo}合" if lo >= hi else f"{lo}合〜{hi}合"
            morning = _morning_rice(lo)
            add_lo = max(lo - morning, 0)
            add_hi = max(hi - morning, 0)
            if add_lo == 0 and add_hi == 0:
                add_str = "0合"
            elif add_lo >= add_hi:
                add_str = f"{add_lo}合"
            else:
                add_str = f"{add_lo}合〜{add_hi}合"
            packs = chazuke_servings_from_sales(r["yhat"], r["ds"].month)
            return pd.Series({"推定炊飯量": est, "朝イチの炊飯量": f"{morning}合", "追加の炊飯量": add_str, "茶漬けパック使用": f"{packs:.0f}個"})

        display_df[["推定炊飯量", "朝イチの炊飯量", "追加の炊飯量", "茶漬けパック使用"]] = display_df.apply(_rice_cols, axis=1)
        display_df = display_df[["日付", "曜日", "予測売上", "下限", "上限", "推定炊飯量", "朝イチの炊飯量", "追加の炊飯量", "茶漬けパック使用"]]
        st.dataframe(display_df.set_index("日付"), use_container_width=True)


with tab2:
    st.subheader(f"{view_label} 月次サマリー")

    # 休業日を除いた月次集計（月キー=yyyymm で期またぎも時系列順）
    _open_mask_tab2 = (view_df["is_closed"] == 0) if "is_closed" in view_df.columns else (view_df["yhat"] > 0)
    open_year_df = view_df[_open_mask_tab2]
    monthly = view_df.groupby("_mkey").agg(
        予測売上合計=("yhat", "sum"),
        祝日数=("is_holiday", "sum"),
        休業日数=("is_closed", "sum") if "is_closed" in view_df.columns else ("yhat", lambda x: (x == 0).sum()),
    ).reset_index()
    monthly.columns = ["mkey", "予測売上合計", "祝日数", "休業日数"]
    monthly = monthly.sort_values("mkey").reset_index(drop=True)
    # 営業日平均 = 合計 ÷ (日数 - 休業日数)
    days_in_month = view_df.groupby("_mkey").size().sort_index().values
    monthly["営業日数"] = days_in_month - monthly["休業日数"].values
    monthly["営業日平均売上"] = (monthly["予測売上合計"] / monthly["営業日数"].replace(0, np.nan)).fillna(0)
    monthly["月"] = monthly["mkey"].map(_mlabel)

    month_labels = monthly["月"]

    # ── 前年（暦年表示）/ 前期（期表示）実績：各月の1年前の実績を sales_df から集計 ──
    _sales_open = sales_df[sales_df["y"] > 0].copy()
    _sales_open["_mkey"] = _sales_open["ds"].dt.year * 100 + _sales_open["ds"].dt.month
    _amon = _sales_open.groupby("_mkey")["y"].agg(["sum", "mean"])
    _prev_keys = monthly["mkey"] - 100  # 1年前の同月
    _prev_total = pd.Series(
        [_amon["sum"].get(pk, float("nan")) for pk in _prev_keys], index=monthly.index
    )
    _prev_avg = pd.Series(
        [_amon["mean"].get(pk, float("nan")) for pk in _prev_keys], index=monthly.index
    )
    _has_prev = _prev_total.notna().any()

    # 月の途中までしかデータがない月は「月次合計」から除外（低い棒に見えて誤解を招くため）
    # ※ 営業日平均は日割りなので部分月でもそのまま表示する
    _incomplete_months = []
    if len(sales_df) > 0:
        _data_first, _data_last = sales_df["ds"].min(), sales_df["ds"].max()
        for _i, _pk in _prev_keys.items():
            _py, _pm = divmod(int(_pk), 100)
            _m_start = pd.Timestamp(_py, _pm, 1)
            _m_end = _m_start + pd.offsets.MonthEnd(0)
            if pd.notna(_prev_total[_i]) and (_m_start < _data_first or _m_end > _data_last):
                _prev_total[_i] = float("nan")
                _incomplete_months.append(f"{_py}年{_pm}月")

    # ── グラフ①：月次売上合計 ──
    st.markdown("**月次売上合計**")
    fig_monthly = go.Figure()
    fig_monthly.add_trace(go.Bar(
        x=month_labels,
        y=monthly["予測売上合計"],
        text=monthly["予測売上合計"].map(lambda x: f"¥{x/10000:.0f}万"),
        textposition="outside",
        marker_color="steelblue",
        name="予測" if fiscal_mode else f"{forecast_year}年予測",
    ))
    if _has_prev:
        fig_monthly.add_trace(go.Bar(
            x=month_labels,
            y=_prev_total.values,
            marker_color="#cfd8dc",
            name=_view_prev_name,
            hovertemplate="¥%{y:,.0f}<extra></extra>",
        ))
    _mtotal_max = max(monthly["予測売上合計"].max(), (_prev_total.max() if _has_prev else 0))
    fig_monthly.update_layout(
        barmode="group", bargap=0.25, bargroupgap=0.1,
        xaxis_title="月", yaxis_title="売上合計（円）",
        yaxis_tickformat=",",
        yaxis_range=[0, _mtotal_max * 1.15],
        height=350, margin=dict(t=20),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    st.plotly_chart(fig_monthly, use_container_width=True)
    if _incomplete_months:
        _im_str = "・".join(_incomplete_months)
        st.caption(f"※ {_im_str} は月の途中までの実績のため、月次合計グラフには表示していません（営業日平均には反映）")

    # 月次営業日平均をフロア適用後の値で上書き
    open_avg_by_month = (
        open_forecast.groupby("_mkey")["yhat"].mean()
    )
    monthly["営業日平均売上"] = monthly["mkey"].map(open_avg_by_month).fillna(0)
    monthly["月次下限達成"] = monthly["営業日平均売上"].apply(
        lambda x: "✅" if x >= min_monthly_avg else "⚠️ 下限未満"
    )

    # ── グラフ②：営業日平均売上（下限ライン付き）──
    st.markdown("**営業日あたり平均売上**")
    bar_colors = [
        "steelblue" if v >= min_monthly_avg else "tomato"
        for v in monthly["営業日平均売上"]
    ]
    fig_avg = go.Figure()
    fig_avg.add_trace(go.Bar(
        x=month_labels,
        y=monthly["営業日平均売上"],
        text=monthly["営業日平均売上"].map(lambda x: f"¥{x:,.0f}"),
        textposition="outside",
        marker_color=bar_colors,
        name="予測" if fiscal_mode else f"{forecast_year}年予測",
    ))
    if _has_prev:
        fig_avg.add_trace(go.Bar(
            x=month_labels,
            y=_prev_avg.values,
            marker_color="#cfd8dc",
            name=_view_prev_name,
            hovertemplate="¥%{y:,.0f}<extra></extra>",
        ))
    # 月次下限ライン
    fig_avg.add_hline(
        y=min_monthly_avg,
        line_dash="dash", line_color="tomato",
        annotation_text=f"月次下限 ¥{min_monthly_avg:,}",
        annotation_position="top left",
    )
    # 年間下限ライン
    fig_avg.add_hline(
        y=min_annual_avg,
        line_dash="dot", line_color="orange",
        annotation_text=f"年間下限 ¥{min_annual_avg:,}",
        annotation_position="top right",
    )
    _mavg_max = max(monthly["営業日平均売上"].max(), (_prev_avg.max() if _has_prev else 0))
    fig_avg.update_layout(
        barmode="group", bargap=0.25, bargroupgap=0.1,
        xaxis_title="月", yaxis_title="営業日平均（円）",
        yaxis_tickformat=",",
        yaxis_range=[0, _mavg_max * 1.2],
        height=380, margin=dict(t=20),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    st.plotly_chart(fig_avg, use_container_width=True)

    # ── テーブル ──
    monthly_display = monthly.drop(columns=["mkey"]).copy()
    monthly_display = monthly_display[["月", "予測売上合計", "祝日数", "休業日数", "営業日数", "営業日平均売上", "月次下限達成"]]
    monthly_display["予測売上合計"] = monthly_display["予測売上合計"].map(lambda x: f"¥{x:,.0f}")
    monthly_display["営業日平均売上"] = monthly_display["営業日平均売上"].map(lambda x: f"¥{x:,.0f}")
    monthly_display["祝日数"] = monthly_display["祝日数"].astype(int)
    monthly_display["休業日数"] = monthly_display["休業日数"].astype(int)
    monthly_display["営業日数"] = monthly_display["営業日数"].astype(int)
    st.dataframe(monthly_display.set_index("月"), use_container_width=True)

with tab3:
    st.subheader("🎯 予測 vs 実績 比較")

    # 表示期間内の実績（本日より前のみ）と当初予測を突き合わせる
    _act_view = sales_df[
        (sales_df["ds"].dt.date >= view_start) &
        (sales_df["ds"].dt.date <= view_end) &
        (sales_df["y"] > 0) &
        (sales_df["ds"].dt.date < date.today())
    ].copy()

    if len(_act_view) == 0:
        st.info(f"{view_label}の実績データがまだありません。実績が入力されると自動で比較が表示されます。")
    else:
        comparison_view = view_initial_df[["ds", "yhat", "yhat_lower", "yhat_upper", "_mkey"]].merge(
            _act_view.rename(columns={"y": "actual"}),
            on="ds", how="left",
        )
        comparison_view["error"] = comparison_view["yhat"] - comparison_view["actual"]
        comparison_view["error_pct"] = (comparison_view["error"] / comparison_view["actual"] * 100).round(1)

        # 月次比較
        monthly_cmp = comparison_view.dropna(subset=["actual"]).groupby("_mkey").agg(
            予測=("yhat", "sum"),
            実績=("actual", "sum"),
        ).reset_index()
        monthly_cmp = monthly_cmp.sort_values("_mkey").reset_index(drop=True)
        monthly_cmp["月"] = monthly_cmp["_mkey"].map(_mlabel)
        monthly_cmp["達成率"] = (monthly_cmp["実績"] / monthly_cmp["予測"] * 100).round(1)
        monthly_cmp["差分"] = monthly_cmp["実績"] - monthly_cmp["予測"]

        # 月次棒グラフ
        fig_cmp = go.Figure()
        fig_cmp.add_trace(go.Bar(
            name="予測", x=monthly_cmp["月"],
            y=monthly_cmp["予測"], marker_color="lightsalmon",
        ))
        fig_cmp.add_trace(go.Bar(
            name="実績", x=monthly_cmp["月"],
            y=monthly_cmp["実績"], marker_color="steelblue",
        ))
        fig_cmp.update_layout(
            barmode="group", yaxis_tickformat=",", height=380,
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        )
        st.plotly_chart(fig_cmp, use_container_width=True)

        # 達成率ゲージ
        cols = st.columns(len(monthly_cmp))
        for i, row in monthly_cmp.iterrows():
            rate = row["達成率"]
            delta_color = "normal" if rate >= 95 else "inverse"
            cols[i].metric(
                label=row["月"],
                value=f"{rate:.1f}%",
                delta=f"¥{row['差分']:+,.0f}",
                delta_color=delta_color,
            )

        st.markdown("---")

        # 日次比較グラフ
        st.markdown("**日次 予測 vs 実績**")
        daily_cmp = comparison_view.dropna(subset=["actual"]).copy()
        fig_daily = go.Figure()
        fig_daily.add_trace(go.Scatter(
            x=daily_cmp["ds"], y=daily_cmp["actual"],
            mode="markers", name="実績",
            marker=dict(color="steelblue", size=5),
        ))
        fig_daily.add_trace(go.Scatter(
            x=daily_cmp["ds"], y=daily_cmp["yhat"],
            mode="lines", name="予測",
            line=dict(color="darkorange", width=2),
        ))
        # 誤差が大きい日（±20%超）をハイライト
        big_error = daily_cmp[daily_cmp["error_pct"].abs() > 20]
        if len(big_error) > 0:
            fig_daily.add_trace(go.Scatter(
                x=big_error["ds"], y=big_error["actual"],
                mode="markers", name="誤差±20%超",
                marker=dict(color="red", size=9, symbol="circle-open", line=dict(width=2)),
            ))
        fig_daily.update_layout(
            yaxis_tickformat=",", height=380, hovermode="x unified",
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        )
        st.plotly_chart(fig_daily, use_container_width=True)

        # 月次サマリーテーブル
        with st.expander("📋 月次比較テーブル"):
            tbl = monthly_cmp.drop(columns=["_mkey"]).copy()
            tbl = tbl[["月", "予測", "実績", "達成率", "差分"]]
            tbl["予測"] = tbl["予測"].map(lambda x: f"¥{x:,.0f}")
            tbl["実績"] = tbl["実績"].map(lambda x: f"¥{x:,.0f}")
            tbl["差分"] = tbl["差分"].map(lambda x: f"¥{x:+,.0f}")
            tbl["達成率"] = tbl["達成率"].map(lambda x: f"{x:.1f}%")
            st.dataframe(tbl.set_index("月"), use_container_width=True)

with tab4:
    st.subheader("売上予測の要因分解")
    st.caption("各要因が売上にどれだけ影響しているか（乗算モデルのため相対値）")

    # Prophet コンポーネントプロット
    component_cols = [c for c in ["trend", "weekly", "yearly", "monthly", "holidays"] if c in forecast.columns]

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("**📈 トレンド**")
        fig_trend = go.Figure()
        fig_trend.add_trace(go.Scatter(x=forecast["ds"], y=forecast["trend"], mode="lines", line=dict(color="steelblue")))
        fig_trend.update_layout(height=250, margin=dict(l=0, r=0, t=0, b=0), yaxis_tickformat=",")
        st.plotly_chart(fig_trend, use_container_width=True)

    with col2:
        st.markdown("**📅 週次季節性（曜日効果）**")
        if "weekly" in forecast.columns:
            weekly_avg = forecast.groupby(forecast["ds"].dt.dayofweek)["weekly"].mean().reset_index()
            weekly_avg.columns = ["dayofweek", "weekly"]
            dow_labels = ["月", "火", "水", "木", "金", "土", "日"]
            weekly_avg["曜日"] = weekly_avg["dayofweek"].map(lambda x: dow_labels[x])
            fig_weekly = go.Figure(go.Bar(
                x=weekly_avg["曜日"], y=weekly_avg["weekly"],
                marker_color=["steelblue"] * 5 + ["tomato"] * 2,
            ))
            fig_weekly.update_layout(height=250, margin=dict(l=0, r=0, t=0, b=0))
            st.plotly_chart(fig_weekly, use_container_width=True)

    col3, col4 = st.columns(2)

    with col3:
        st.markdown("**🗓️ 年次季節性（月次変動）**")
        if "yearly" in forecast.columns:
            yearly_avg = forecast.groupby(forecast["ds"].dt.month)["yearly"].mean().reset_index()
            yearly_avg.columns = ["month", "yearly"]
            yearly_avg["月"] = yearly_avg["month"].astype(str) + "月"
            fig_yearly = go.Figure(go.Bar(x=yearly_avg["月"], y=yearly_avg["yearly"], marker_color="mediumseagreen"))
            fig_yearly.update_layout(height=250, margin=dict(l=0, r=0, t=0, b=0))
            st.plotly_chart(fig_yearly, use_container_width=True)

    with col4:
        st.markdown("**🎌 祝日効果**")
        if "holidays" in forecast.columns:
            holiday_effect = forecast[forecast["holidays"] != 0][["ds", "holidays"]].copy()
            if len(holiday_effect) > 0:
                holiday_effect = holiday_effect.merge(
                    holidays_df[["ds", "holiday"]].rename(columns={"holiday": "祝日名"}),
                    on="ds", how="left",
                )
                holiday_effect = holiday_effect.groupby("祝日名")["holidays"].mean().sort_values()
                fig_hol = go.Figure(go.Bar(
                    x=holiday_effect.values,
                    y=holiday_effect.index,
                    orientation="h",
                    marker_color=["tomato" if v < 0 else "steelblue" for v in holiday_effect.values],
                ))
                fig_hol.update_layout(height=250, margin=dict(l=0, r=0, t=0, b=0))
                st.plotly_chart(fig_hol, use_container_width=True)

with tab5:
    st.subheader("過去データ概要")

    # 休業日パターン表示
    with st.expander("🗓️ 休業日パターン分析", expanded=True):
        st.dataframe(closed_info["stats"].set_index("曜日"), use_container_width=True)
        if closed_info["closed_weekdays"]:
            dow_labels_map = {0: "月", 1: "火", 2: "水", 3: "木", 4: "金", 5: "土", 6: "日"}
            names = "・".join(dow_labels_map[d] for d in sorted(closed_info["closed_weekdays"]))
            st.write(f"**定休日（休業率70%以上）：{names}曜日**")
        if closed_info["closed_dates"]:
            st.write(f"臨時休業日（定休日以外で売上0円）：{len(closed_info['closed_dates'])}日")

    fig_hist = go.Figure()
    # 営業日と休業日を色分けして表示
    open_df = sales_df[sales_df["y"] > 0]
    closed_df = sales_df[sales_df["y"] == 0]
    if len(closed_df) > 0:
        fig_hist.add_trace(go.Scatter(
            x=closed_df["ds"], y=closed_df["y"],
            mode="markers", name="休業日",
            marker=dict(color="lightgray", size=4),
        ))
    fig_hist.add_trace(go.Scatter(
        x=open_df["ds"], y=open_df["y"],
        mode="lines", name="実績売上（営業日）",
        line=dict(color="steelblue", width=1),
    ))
    # 30日移動平均
    sales_df_sorted = sales_df.sort_values("ds")
    sales_df_sorted["ma30"] = sales_df_sorted["y"].rolling(30, center=True).mean()
    fig_hist.add_trace(go.Scatter(
        x=sales_df_sorted["ds"], y=sales_df_sorted["ma30"],
        mode="lines", name="30日移動平均",
        line=dict(color="darkorange", width=2),
    ))
    fig_hist.update_layout(
        xaxis_title="日付", yaxis_title="売上（円）",
        yaxis_tickformat=",", height=400,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    st.plotly_chart(fig_hist, use_container_width=True)

    # 曜日別平均
    st.markdown("**曜日別 平均売上**")
    dow_labels = ["月", "火", "水", "木", "金", "土", "日"]
    dow_avg = sales_df.copy()
    dow_avg["曜日"] = dow_avg["ds"].dt.dayofweek.map(lambda x: dow_labels[x])
    dow_avg = dow_avg.groupby("曜日")["y"].mean().reindex(dow_labels)
    fig_dow = go.Figure(go.Bar(
        x=dow_avg.index, y=dow_avg.values,
        marker_color=["steelblue"] * 5 + ["tomato"] * 2,
        text=dow_avg.values.astype(int),
        texttemplate="¥%{text:,}",
        textposition="outside",
    ))
    fig_dow.update_layout(yaxis_tickformat=",", height=300)
    st.plotly_chart(fig_dow, use_container_width=True)

    # 天候データが揃っている場合
    if len(historical_weather) > 0 and "temp_avg" in historical_weather.columns:
        weather_sales = sales_df.merge(
            historical_weather[["ds", "temp_avg", "is_rain"]],
            on="ds", how="inner",
        )
        if len(weather_sales) > 0:
            col1, col2 = st.columns(2)
            with col1:
                st.markdown("**気温と売上の関係**")
                fig_temp = px.scatter(
                    weather_sales, x="temp_avg", y="y",
                    trendline="ols", opacity=0.4,
                    labels={"temp_avg": "平均気温(℃)", "y": "売上(円)"},
                )
                fig_temp.update_layout(height=300, yaxis_tickformat=",")
                st.plotly_chart(fig_temp, use_container_width=True)

            with col2:
                st.markdown("**雨天の影響（月別・季節補正済み）**")
                # 単純平均では季節の混同が生じるため、同月内で比較する
                ws = weather_sales[weather_sales["y"] > 0].copy()
                ws["month"] = ws["ds"].dt.month
                rain_by_month = (
                    ws.groupby(["month", "is_rain"])["y"]
                    .mean().unstack(fill_value=np.nan)
                )
                if 0 in rain_by_month.columns and 1 in rain_by_month.columns:
                    rain_by_month["effect"] = rain_by_month[1] - rain_by_month[0]
                    rain_by_month = rain_by_month.dropna(subset=["effect"])
                    colors = ["tomato" if v < 0 else "steelblue" for v in rain_by_month["effect"]]
                    fig_rain = go.Figure(go.Bar(
                        x=[f"{m}月" for m in rain_by_month.index],
                        y=rain_by_month["effect"],
                        marker_color=colors,
                        text=rain_by_month["effect"].map(lambda x: f"¥{x:+,.0f}"),
                        textposition="outside",
                    ))
                    fig_rain.add_hline(y=0, line_color="gray", line_width=1)
                    avg_effect = rain_by_month["effect"].mean()
                    fig_rain.update_layout(
                        height=300, yaxis_tickformat=",",
                        xaxis_title="月", yaxis_title="雨天日 − 晴天日（円）",
                    )
                    st.plotly_chart(fig_rain, use_container_width=True)
                    direction = f"▼ 平均 ¥{abs(avg_effect):,.0f} 減" if avg_effect < 0 else f"▲ 平均 ¥{avg_effect:,.0f} 増"
                    st.caption(f"月内比較による雨天影響: {direction}（赤＝雨で減収、青＝雨で増収）")
