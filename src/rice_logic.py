"""
Kichi ご飯・青パック運用ロジック（Claude Code 引き継ぎ用モジュール）
=====================================================================

このモジュールは、Kichi の「炊飯量最適化」に必要な計算を関数化したものです。
売上予測プログラムから import して使うことを想定しています。

前提となるドメイン知識（会話で確定した内容）:
- 余ったご飯は 150g/個 で青パック化 → 冷凍。
- パックは主に「茶漬け」に使う。茶漬け 1 食 = 1 パック(150g)。
- パックは古いものから使う(FIFO)。10 日以内に使い切る。
- 10 日で使い切れなかったパックはオーナーが自宅で消費(= 売上にならない)。
- パック在庫が尽きたら、茶漬けは炊き立てご飯で作る(当日の炊飯量から出る)。
- 茶漬けは商品別売上の約 10% を占める。土日は平日の約 2.5 倍出る。

単位に注意:
- 「合」= 炊飯の単位。1 合 = 炊き上がり GO_G グラム(=330g)。
- 「個」= 青パックの個数。1 個 = PACK_G グラム(=150g) = 茶漬け 1 食分。

すべて標準ライブラリのみ。外部依存なし。
（原本: ~/Claude/Projects/Kichi 経営/kichi_rice_logic.py。仕様は同フォルダの
　炊飯量ロジック_引き継ぎ仕様書.md を参照。月別定数は月次で再キャリブレーションする）
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
import math

# =====================================================================
# 前提定数（キャリブレーション値）
#   ここを変えれば全計算が変わる。実績が増えたら更新する。
# =====================================================================
PACK_G = 150          # 青パック 1 個の重さ(g) = 茶漬け 1 食分
GO_G = 330            # ご飯 1 合の炊き上がり重さ(g)
SHELF_DAYS = 10       # パックの賞味期限(日)。これを超えたら自宅消費
CHA_SHARE = 0.0995    # 茶漬けが商品別売上に占める割合(6月実績: 63,280 / 635,780)
CHA_PRICE = 1055      # 茶漬け 1 食の平均単価(円)
WEEKEND_RATIO = 2.5   # 土日の茶漬け出数 / 平日の茶漬け出数

# =====================================================================
# ★季節性パラメータ（月別キャリブレーション）★
#   重要: 茶漬けの売上構成比は季節で大きく動く（夏に急増）。
#   6月と7月で構成比がほぼ倍違う（9.95% → 17.9%）。月次で更新すること。
#   実績が増えたら各 dict に月を追加する。将来は「最高気温」連動が望ましい。
# =====================================================================
# 茶漬けの売上構成比（対 商品別売上）
MONTHLY_CHA_SHARE = {6: 0.0995, 7: 0.179}
# 茶漬けの平均単価(円)
MONTHLY_CHA_PRICE = {6: 1055, 7: 1065}
# 売上1円あたりの「ご飯もの実需」グラム = (ΣK*GO_G - ΣL*PACK_G)/Σ売上
#   6月: (349*330-120*150)/642,508 = 0.15124
#   7月: (535*330-291*150)/1,211,237 = 0.10973  ← 夏は非ご飯商品(冷/ジェラート)比率↑で低下
MONTHLY_FRESH_G_PER_YEN = {6: 0.15124, 7: 0.10973}

# データが無い月に使うフォールバック（既知月の単純平均）
DEFAULT_CHA_SHARE = sum(MONTHLY_CHA_SHARE.values()) / len(MONTHLY_CHA_SHARE)
DEFAULT_CHA_PRICE = sum(MONTHLY_CHA_PRICE.values()) / len(MONTHLY_CHA_PRICE)
DEFAULT_FRESH_G_PER_YEN = sum(MONTHLY_FRESH_G_PER_YEN.values()) / len(MONTHLY_FRESH_G_PER_YEN)


def get_cha_share(month: int | None) -> float:
    """月の茶漬け構成比。未知月はフォールバック。"""
    return MONTHLY_CHA_SHARE.get(month, DEFAULT_CHA_SHARE)


def get_cha_price(month: int | None) -> float:
    return MONTHLY_CHA_PRICE.get(month, DEFAULT_CHA_PRICE)


def get_fresh_ratio(month: int | None) -> float:
    return MONTHLY_FRESH_G_PER_YEN.get(month, DEFAULT_FRESH_G_PER_YEN)


def is_weekend(weekday: str) -> bool:
    """曜日文字('月'..'日')が土日なら True。祝日を土日扱いしたい場合は呼び出し側で。"""
    return weekday in ("土", "日")


# =====================================================================
# 1. 売上 → 茶漬け食数
# =====================================================================
def chazuke_servings_from_sales(sales_yen: float, month: int | None = None) -> float:
    """その日(or 期間)の売上金額から茶漬け食数を推定する。

    茶漬け売上 = 売上 * 構成比(月別)、それを平均単価(月別)で割る。
    month を渡すと季節性を反映する（未指定なら既知月の平均でフォールバック）。
    返り値は食数(= 必要パック数)。小数のまま返すので、合計してから丸めると誤差が小さい。
    """
    return sales_yen * get_cha_share(month) / get_cha_price(month)


def chazuke_daily_rates(total_servings: float, weekday_days: int,
                        weekend_days: int, ratio: float = WEEKEND_RATIO):
    """月間の茶漬け総食数を、平日 / 土日の 1 日あたり食数に分解する。

    連立: weekday_rate * weekday_days + (ratio*weekday_rate) * weekend_days = total
    返り値: (平日食数/日, 土日食数/日)
    """
    weekday_rate = total_servings / (weekday_days + weekend_days * ratio)
    return weekday_rate, weekday_rate * ratio


# =====================================================================
# 2. 売上 → ご飯もの実需(合) → 適正炊飯量(合)
# =====================================================================
def fresh_go_demand_from_sales(sales_yen: float, month: int | None = None) -> float:
    """売上金額から『ご飯もの実需(合)』を推定する(パックに回さず客へ出る分)。
    month で季節性(夏は1円あたりのご飯量が減る)を反映。"""
    return sales_yen * get_fresh_ratio(month) / GO_G


def optimal_cook_go(fresh_go: float, chazuke_servings: float,
                    round_up: bool = True) -> float:
    """適正な『合計炊飯量(合)』を返す。

    考え方: パック在庫を一定に保つには、その日に作るパック(=余り) を
            その日に消費する茶漬け食数と等しくすればよい。よって
            適正炊飯 = ご飯もの実需 + 茶漬け必要分(パック補充分)。

    fresh_go          : ご飯もの実需(合)
    chazuke_servings  : その日の茶漬け食数(= 補充したいパック数)
    round_up          : True なら実務に合わせて 1 合単位で切り上げ
    """
    raw = fresh_go + chazuke_servings * PACK_G / GO_G
    return math.ceil(raw) if round_up else raw


# =====================================================================
# 3. 青パック在庫シミュレーション(FIFO・10日賞味期限)
# =====================================================================
@dataclass
class DayInput:
    day: date
    weekday: str            # '月'..'日'
    cooked_go: float | None  # 実際 or 計画の合計炊飯量(合)。休業日は None
    packed: float | None     # その日パック化した個数。休業日は None
    chazuke_need: float | None = None  # 茶漬け需要(食)。None なら平日/土日レートで補完


@dataclass
class DayResult:
    day: date
    weekday: str
    open_inv: float = 0.0     # 当日開始時の在庫(個)
    made: float = 0.0         # パック製造(個)
    need: float = 0.0         # 茶漬け需要(食)
    used_from_pack: float = 0.0  # パックで賄えた茶漬け(個)
    used_fresh: float = 0.0   # パック在庫切れで炊き立てを使った分(食)
    expired_home: float = 0.0  # 賞味期限切れ→自宅消費(個)
    end_inv: float = 0.0      # 当日終了時の在庫(個)
    closed: bool = False


def simulate_pack_inventory(days: list[DayInput],
                            start_lots: list[tuple[date, float]] | None = None,
                            weekday_rate: float | None = None,
                            weekend_rate: float | None = None) -> list[DayResult]:
    """パック在庫を日次でシミュレートする。

    days        : DayInput のリスト(日付昇順)
    start_lots  : 開始時の在庫ロット [(製造日, 個数), ...]。ウォームアップ用
    weekday_rate/weekend_rate : chazuke_need 未指定日に使う 1 日食数。
                  None の場合、chazuke_need は各 DayInput に入っている前提。

    在庫は (製造日, 残個数) のロットで持ち、FIFO で古い順に消費。
    賞味期限は「経過日数 >= SHELF_DAYS」で切れる → 自宅消費に計上。
    """
    inv: list[list] = [[d, q] for d, q in (start_lots or [])]
    results: list[DayResult] = []

    for di in days:
        res = DayResult(day=di.day, weekday=di.weekday)
        res.open_inv = sum(q for _, q in inv)

        if di.cooked_go is None:  # 休業日: 在庫は据え置き
            res.closed = True
            res.end_inv = res.open_inv
            results.append(res)
            continue

        # 茶漬け需要を決める
        if di.chazuke_need is not None:
            need = di.chazuke_need
        elif is_weekend(di.weekday):
            need = weekend_rate or 0.0
        else:
            need = weekday_rate or 0.0
        res.need = need

        # 1) 茶漬けを在庫(パック)から FIFO 消費
        remaining = need
        while remaining > 1e-9 and inv:
            lot = inv[0]
            take = min(lot[1], remaining)
            lot[1] -= take
            remaining -= take
            res.used_from_pack += take
            if lot[1] <= 1e-9:
                inv.pop(0)
        res.used_fresh = remaining  # 在庫で足りず炊き立てを使った分

        # 2) 賞味期限切れ → 自宅消費
        kept = []
        for lot_day, q in inv:
            if (di.day - lot_day).days < SHELF_DAYS:
                kept.append([lot_day, q])
            else:
                res.expired_home += q
        inv = kept

        # 3) 当日のパックを在庫に追加
        if di.packed and di.packed > 0:
            inv.append([di.day, di.packed])
            res.made = di.packed

        res.end_inv = sum(q for _, q in inv)
        results.append(res)

    return results


# =====================================================================
# 4. 売上予測 → 1 日分の推奨アウトプット(統合の入口)
# =====================================================================
@dataclass
class DailyPlan:
    day: date
    weekday: str
    predicted_sales: float
    chazuke_servings: float   # 推定茶漬け食数
    fresh_go: float           # ご飯もの実需(合)
    recommended_cook_go: int  # 推奨合計炊飯量(合・切上)
    pack_consumption: float   # 茶漬けで消費するパック数(=chazuke_servings)


def plan_day_from_sales(day: date, weekday: str, predicted_sales: float) -> DailyPlan:
    """売上予測 1 日分から、推奨炊飯量・茶漬け食数・パック消費を返す。
    予測プログラム側で日次予測を回し、この関数に渡すのが基本の統合パターン。
    茶漬け構成比・実需比率は day.month から季節性を自動反映する。
    """
    cha = chazuke_servings_from_sales(predicted_sales, day.month)
    fresh = fresh_go_demand_from_sales(predicted_sales, day.month)
    cook = optimal_cook_go(fresh, cha, round_up=True)
    return DailyPlan(
        day=day, weekday=weekday, predicted_sales=predicted_sales,
        chazuke_servings=cha, fresh_go=fresh,
        recommended_cook_go=int(cook), pack_consumption=cha,
    )


# =====================================================================
# 使い方デモ
# =====================================================================
if __name__ == "__main__":
    # 例: 7月頭の予測売上から推奨炊飯量を出す
    sample = [
        (date(2026, 7, 1), "水", 23210),
        (date(2026, 7, 4), "土", 48634),
        (date(2026, 7, 20), "月", 65143),  # 海の日
    ]
    print("日付       曜 予測売上   茶漬(食) 実需(合) 推奨炊飯(合)")
    for d, w, s in sample:
        p = plan_day_from_sales(d, w, s)
        print(f"{d}  {w}  ¥{s:>7,}  {p.chazuke_servings:5.1f}   {p.fresh_go:5.1f}     {p.recommended_cook_go}")

    # 例: パック在庫シミュレーション
    print("\n-- 在庫シミュレーション(平日1.6/土日3.9食) --")
    days = [
        DayInput(date(2026, 6, 1), "月", 13, 7),
        DayInput(date(2026, 6, 2), "火", 10, 8),
        DayInput(date(2026, 6, 6), "土", 15, 0),
        DayInput(date(2026, 6, 7), "日", 19, 0),
    ]
    for r in simulate_pack_inventory(days, weekday_rate=1.558, weekend_rate=3.896):
        print(f"{r.day} {r.weekday} 製造{r.made:.0f} 消費{r.used_from_pack:.1f} "
              f"炊立て{r.used_fresh:.1f} 期限切れ{r.expired_home:.1f} 在庫残{r.end_inv:.1f}")
