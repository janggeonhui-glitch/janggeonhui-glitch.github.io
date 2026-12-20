# # 서울 지하철, 역마다 성격이 다르다
# ## 승하차 데이터로 "주거지 역"과 "업무지 역"을 구분해 보기
#
# 장건희 (20233156)

# ### 목차
#
# - [1. 데이터 수집](#sec1)
# - [2. 데이터 정리: wide에서 tidy로](#sec2)
# - [3. 탐색적 데이터 분석 (EDA)](#sec3)
# - [4. Hypothesis testing: 평일과 휴일은 정말 다른가?](#sec4)
# - [5. Feature engineering: 역의 "하루 패턴"을 숫자로 만들기](#sec5)
# - [6. K-means clustering: 비슷한 역끼리 묶기](#sec6)
# - [7. PCA: 40차원을 2차원 지도로](#sec7)
# - [8. 군집 검증: 다른 데이터로 확인하기](#sec8)
# - [9. Decision tree: 군집을 간단한 규칙으로 설명하기](#sec9)
# - [10. 결론: 데이터로 본 서울](#sec10)

# ## 들어가며: 왜 지하철 데이터인가
#
# 평일 아침 8시, 2호선 신림역 승강장에는 열차를 두세 대 보내고 나서야 겨우 탈 수 있을 만큼 사람이 몰립니다. 같은 시각 여의도역에서는 반대로 사람들이 쏟아져 내립니다. 서울에 사는 사람이라면 누구나 경험으로 알고 있는 장면이지만, 이 차이를 **숫자로** 보여 줄 수 있을까요? 그리고 서울의 500개가 넘는 역을 사람의 직관 없이 데이터만으로 "주거지 역"과 "업무지 역"으로 나눌 수 있을까요?
#
# 이 주제를 고른 이유는 개인적인 경험 때문입니다. 저도 출퇴근 시간마다 꽉 찬 열차를 몇 대씩 보내며 지하철을 탑니다. 그러다 문득 이런 생각이 들었습니다. **출퇴근 시간에 어느 역에서 사람이 몰리고, 그 사람들이 어느 쪽으로 이동하는지 데이터로 정확히 알 수 있다면, 열차를 필요한 곳에 더 넣어 출퇴근을 조금이라도 수월하게 만들 수 있지 않을까?** 그 첫걸음은 각 역이 사람을 "내보내는" 역인지 "받아들이는" 역인지부터 아는 것입니다. 이 튜토리얼은 바로 그 질문에서 출발합니다.
#
# 이 튜토리얼에서 사용하는 데이터 기준으로 서울 지하철(1호선부터 9호선, 서울시 관할 구간)에서는 **한 달에 약 2억 5천만 번, 하루 평균 약 840만 번**의 승차가 일어납니다. 이 거대한 이동 기록에는 사람들이 어디에 살고 어디에서 일하는지, 주말에는 어디로 놀러 가는지가 그대로 담겨 있습니다. 이런 정보는 여러 분야에서 쓰입니다.
#
# - **교통 정책**: 출퇴근 시간에 어느 역, 어느 방향에 열차를 더 넣어야 하는지 결정하는 근거가 됩니다.
# - **도시 계획**: 집과 직장이 멀리 떨어진 "직주분리" 현상을 확인하고, 새로운 업무지구나 주거단지가 생겼을 때 그 영향을 측정할 수 있습니다.
# - **상권 분석과 부동산**: 휴일에 사람이 몰리는 역은 상권이 강하고, 평일에만 붐비는 역은 오피스 수요가 강하다는 신호입니다.
#
# 데이터 사이언스 관점에서도 이 주제는 좋은 연습 문제입니다. 이 데이터에는 "이 역은 주거지 역이다"라는 **정답 label이 없습니다.** 그래서 label 없이 데이터의 구조를 스스로 찾아내는 **unsupervised learning**(k-means, PCA)이 필요하고, 찾아낸 구조가 정말 의미가 있는지는 **hypothesis testing**과 다른 데이터로 검증해야 합니다.
#
# ### 이 튜토리얼에서 다루는 것
#
# 이 튜토리얼은 데이터 사이언스 파이프라인 전체를 순서대로 따라갑니다.
#
# 1. **데이터 수집**: 서울 열린데이터광장의 Open API와 CSV 파일로 데이터를 가져옵니다.
# 2. **데이터 정리**: 시간대가 열로 펼쳐진 wide 형태의 표를 tidy 형태로 바꾸고, 결측치와 환승역 문제를 처리합니다.
# 3. **탐색적 데이터 분석 (EDA)**: 시간대별 패턴과 역별 차이를 그래프로 확인합니다.
# 4. **Hypothesis testing**: 평일과 휴일의 이용객 차이가 우연인지 검정합니다.
# 5. **Machine learning**: k-means로 역을 군집화하고, PCA로 시각화하고, decision tree로 군집을 해석합니다.
# 6. **결론**: 분석으로 알게 된 서울의 모습을 정리합니다.
#
# Python의 pandas, matplotlib, scipy, scikit-learn을 사용하며, 모든 코드는 아래 셀을 순서대로 실행하면 같은 결과가 나오도록 작성했습니다. 데이터 파일 두 개를 `data` 폴더에 넣으면 바로 실행할 수 있습니다.

# In[ ]:


# --- 사용할 라이브러리 ---
import re
import glob
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import requests
from scipy import stats
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.tree import DecisionTreeClassifier, plot_tree, export_text
from sklearn.model_selection import StratifiedKFold, cross_val_score

warnings.filterwarnings("ignore", category=FutureWarning)

# 그래프에 한글(역 이름)이 깨지지 않도록 Windows 기본 한글 폰트를 사용
plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False
sns.set_theme(style="whitegrid", font="Malgun Gothic")

DATA_DIR = "data"      # CSV 파일을 넣어 둔 폴더
RANDOM_STATE = 42      # k-means, decision tree 결과를 재현하기 위한 seed


# <a id="sec1"></a>
#
# ## 1. 데이터 수집
#
# 이 튜토리얼은 [서울 열린데이터광장](https://data.seoul.go.kr)에서 제공하는 두 가지 공공데이터를 사용합니다. 둘 다 교통카드(선후불 카드와 1회용 카드) 태그 기록을 집계한 것입니다.
#
# | 데이터 | 내용 | 사용 목적 |
# |---|---|---|
# | [서울시 지하철 호선별 역별 시간대별 승하차 인원 정보](https://data.seoul.go.kr/dataList/OA-12252/S/1/datasetView.do) | 월별로 각 역의 1시간 단위 승차·하차 인원 (2015년부터) | 역의 하루 이용 패턴 분석, 군집화 |
# | [서울시 지하철호선별 역별 승하차 인원 정보](https://data.seoul.go.kr/dataList/OA-12914/S/1/datasetView.do) | 날짜별 각 역의 승차·하차 총 인원 | 평일과 휴일 비교 |
#
# 시간대별 데이터는 한 달 합계라서 요일을 구분할 수 없습니다. 그래서 평일과 휴일을 비교하려면 날짜가 있는 일별 데이터가 따로 필요합니다. 이처럼 **하나의 질문에 답하기 위해 여러 출처의 데이터를 합치는 것**은 실제 데이터 분석에서 매우 흔한 일입니다.
#
# ### Open API로 데이터 가져오기
#
# 열린데이터광장은 같은 데이터를 **REST API**로도 제공합니다. URL에 서비스 이름과 조회 범위, 조회할 월을 넣어 HTTP GET 요청을 보내면 JSON 형식으로 결과가 돌아옵니다. 아래 코드는 누구나 쓸 수 있는 `sample` 인증키로 5개 행만 받아 보는 예시입니다. 실제로 전체 데이터를 API로 받으려면 사이트에서 무료 인증키를 발급받아 `sample` 자리에 넣고, 1000행씩 나눠서 여러 번 요청하면 됩니다. API와 JSON 파싱에 대해 더 알고 싶다면 [requests 공식 문서](https://requests.readthedocs.io/)를 참고하세요.

# In[ ]:


# 서울 열린데이터광장 Open API 예시 (공개 sample key는 한 번에 5행까지만 반환)
API_URL = "http://openapi.seoul.go.kr:8088/sample/json/CardSubwayTime/1/5/202611"

try:
    response = requests.get(API_URL, timeout=10)
    response.raise_for_status()
    payload = response.json()                       # JSON 문자열 -> Python dict
    api_rows = payload["CardSubwayTime"]["row"]     # 실제 데이터는 "row" 안에 list로 들어 있음
    api_sample = pd.DataFrame(api_rows)
    print("전체 행 수:", payload["CardSubwayTime"]["list_total_count"])
    display(api_sample.iloc[:, :9])
except (requests.RequestException, KeyError, ValueError) as err:
    print("API 요청에 실패했습니다:", err)


# In[ ]:


def read_korean_csv(path):
    """서울시 CSV는 파일마다 인코딩이 달라서(UTF-8 / CP949) 둘 다 시도해서 읽는다."""
    for encoding in ("utf-8-sig", "cp949"):
        try:
            # index_col=False: 줄 끝에 쉼표가 붙어 있어도 열이 한 칸씩 밀리지 않게 함
            df = pd.read_csv(path, encoding=encoding, index_col=False, low_memory=False)
            df.columns = df.columns.str.strip()
            return df
        except UnicodeDecodeError:
            continue
    raise ValueError(f"{path}: 인코딩을 알 수 없습니다")


def clean_station_name(name):
    """'서울역(1호선)'처럼 괄호가 붙은 이름을 '서울역'으로 통일한다."""
    return re.sub(r"\(.*?\)", "", str(name)).strip()


def to_number(series):
    """'1,234' 같은 문자열도 숫자로 바꾼다. 바꿀 수 없는 값은 NaN."""
    return pd.to_numeric(series.astype(str).str.replace(",", ""), errors="coerce")


# 시간대별 데이터: 파일 이름에 '시간대'가 들어간 CSV 하나
hourly_path = [p for p in glob.glob(f"{DATA_DIR}/*.csv") if "시간대" in p][0]
hourly_raw = read_korean_csv(hourly_path)
print(hourly_path, hourly_raw.shape)
hourly_raw.head(3)


# API는 소량의 최신 데이터를 자동으로 받을 때 편리하지만, 몇 년 치 데이터를 한 번에 분석할 때는 사이트에서 CSV 파일을 내려받는 편이 빠릅니다. 위에서 정의한 `read_korean_csv` 함수는 한국 공공데이터에서 자주 생기는 두 가지 문제를 처리합니다. 하나는 파일마다 인코딩이 UTF-8이거나 CP949로 다르다는 점이고, 다른 하나는 줄 끝에 쉼표가 붙어 있어 열이 한 칸씩 밀리는 문제입니다.
#
# <a id="sec2"></a>
#
# ## 2. 데이터 정리: wide에서 tidy로
#
# 위 표를 보면 한 행에 한 역의 한 달 기록이 들어 있고, **시간대와 승차/하차 구분이 열 이름 안에** 들어 있습니다("07시-08시 승차인원" 같은 식으로 48개 열). 사람이 보기에는 편하지만 분석하기에는 불편한 **wide 형태**입니다. 예를 들어 "08시 하차 인원이 많은 역"을 찾으려면 특정 열 이름을 직접 골라야 합니다.
#
# Hadley Wickham의 [Tidy Data](https://www.jstatsoft.org/article/view/v059i10) 원칙에 따르면 깔끔한 데이터는 다음 세 가지를 만족합니다.
#
# 1. 각 변수(variable)는 하나의 열이다.
# 2. 각 관측(observation)은 하나의 행이다.
# 3. 각 관측 단위는 하나의 표를 이룬다.
#
# 여기서 "시간대"와 "승차/하차"는 열 이름이 아니라 **변수의 값**이어야 합니다. pandas의 [`melt`](https://pandas.pydata.org/docs/reference/api/pandas.melt.html)를 사용하면 48개의 열을 `hour`, `direction`, `riders` 세 개의 열로 바꿀 수 있습니다. 바꾼 뒤에는 한 행이 "어느 달, 어느 호선, 어느 역, 몇 시, 승차인지 하차인지, 몇 명인지"라는 하나의 관측이 됩니다.
#
# 분석 기간은 가장 최근 12개월로 정했습니다. 한두 달만 쓰면 방학이나 명절 같은 계절 효과가 결과를 왜곡할 수 있지만, 1년 전체를 쓰면 이런 효과가 고르게 섞입니다.

# In[ ]:


# 열 이름을 역할별로 찾기 (파일 버전에 따라 '지하철역'/'역명' 등 이름이 조금씩 다름)
month_col = next(c for c in hourly_raw.columns if "월" in c and "사용" in c)
line_col = next(c for c in hourly_raw.columns if "호선" in c)
station_col = next(c for c in hourly_raw.columns if "역" in c and c not in (line_col,))
slot_cols = [c for c in hourly_raw.columns if re.search(r"\d{2}시-\d{2}시", c)]
print("월:", month_col, "| 호선:", line_col, "| 역:", station_col, "| 시간대 열 수:", len(slot_cols))

# 분석 기간: 가장 최근 12개월 (계절 효과가 한쪽으로 치우치지 않도록 1년 전체 사용)
hourly_raw[month_col] = hourly_raw[month_col].astype(str).str[:6]
recent_months = sorted(hourly_raw[month_col].unique())[-12:]
hourly_recent = hourly_raw[hourly_raw[month_col].isin(recent_months)].copy()
print("분석 기간:", recent_months[0], "~", recent_months[-1], "/", len(hourly_recent), "행")

# wide -> long (tidy): 한 행 = (월, 호선, 역, 시간대, 승차/하차) 하나의 관측
hourly_long = hourly_recent.melt(
    id_vars=[month_col, line_col, station_col],
    value_vars=slot_cols,
    var_name="slot",
    value_name="riders",
)
slot_parts = hourly_long["slot"].str.extract(r"(\d{2})시-\d{2}시\s*(승차|하차)")
hourly_long["hour"] = slot_parts[0].astype(int)
hourly_long["direction"] = slot_parts[1]
hourly_long["riders"] = to_number(hourly_long["riders"])
hourly_long["station"] = hourly_long[station_col].map(clean_station_name)
hourly_long = hourly_long.rename(columns={month_col: "month", line_col: "line"})
hourly_long = hourly_long[["month", "line", "station", "hour", "direction", "riders"]]
hourly_long.head()


# ### 결측치와 환승역 처리
#
# 데이터를 분석하기 전에 항상 빠진 값이 있는지 확인해야 합니다. 이 데이터에는 결측치가 거의 없지만, **12개월 내내 기록이 있는 역과 그렇지 않은 역**이 있습니다. 분석 기간 중에 새로 개통한 역은 몇 달 치 기록만 있기 때문입니다. 이런 역의 합계를 그대로 쓰면 이용객이 적은 역으로 잘못 판단하게 되므로, 아래에서는 **역이 존재한 달 수로 나눠 "한 달 평균"을 구합니다.**
#
# 교통카드 집계에서 비어 있는 칸은 "측정 실패"가 아니라 "그 시간대에 이용 기록이 없음"을 뜻하므로 0으로 채웠습니다. 결측치의 종류(MCAR, MAR, MNAR)와 처리 방법을 더 공부하고 싶다면 Stef van Buuren의 [Flexible Imputation of Missing Data](https://stefvanbuuren.name/fimd/)가 좋은 참고서입니다.
#
# 또 하나의 문제는 **환승역**입니다. 예를 들어 왕십리역은 2호선, 5호선, 경의중앙선, 수인분당선 기록이 각각 따로 있습니다. 이 튜토리얼의 관심사는 "역이라는 장소의 성격"이므로, 호선과 관계없이 **역 이름 기준으로 합쳤습니다.**

# In[ ]:


print("결측치 개수:\n", hourly_long.isna().sum(), sep="")

# 달마다 역이 몇 번 나오는지: 12개월 내내 있는 역과 중간에 생긴 역을 구분
months_per_station = hourly_long.groupby("station")["month"].nunique()
print("\n12개월 모두 데이터가 있는 역:", (months_per_station == 12).sum(),
      "/ 전체 역:", months_per_station.size)

# 결측치는 0명으로 간주 (교통카드 집계에서 빈 값은 '이용 기록 없음'을 뜻함)
hourly_long["riders"] = hourly_long["riders"].fillna(0)


# In[ ]:


# 환승역은 호선마다 따로 집계되어 있으므로 역 이름 기준으로 합친다.
# 그리고 역이 존재한 달 수로 나눠 '한 달 평균' 승하차 인원으로 만든다.
station_hour = (
    hourly_long.groupby(["station", "hour", "direction"])["riders"].sum()
    .div(months_per_station, level="station")
    .rename("monthly_riders")
    .reset_index()
)
station_hour.head()


# <a id="sec3"></a>
#
# ## 3. 탐색적 데이터 분석 (EDA)
#
# 모델을 만들기 전에 데이터를 직접 눈으로 보는 단계입니다. 먼저 서울 지하철 전체의 시간대별 승하차 인원을 그려 보겠습니다.

# In[ ]:


# 시간 순서를 04시부터 다음날 03시까지로 맞춘다 (지하철 운행 하루 기준)
HOUR_ORDER = list(range(4, 24)) + list(range(0, 4))

system_hour = (
    station_hour.groupby(["hour", "direction"])["monthly_riders"].sum()
    .unstack("direction")
    .reindex(HOUR_ORDER)
)

fig, ax = plt.subplots(figsize=(11, 4.5))
x = range(len(HOUR_ORDER))
ax.plot(x, system_hour["승차"] / 1e6, marker="o", label="승차")
ax.plot(x, system_hour["하차"] / 1e6, marker="o", label="하차")
ax.set_xticks(list(x))
ax.set_xticklabels([f"{h:02d}" for h in HOUR_ORDER])
ax.set_xlabel("시간대 (시)")
ax.set_ylabel("한 달 평균 인원 (백만 명)")
ax.set_title("서울 지하철 전체: 시간대별 승하차 인원")
ax.legend()
plt.show()


# 예상대로 **출근 시간(07시, 08시)과 퇴근 시간(17시, 18시)에 두 개의 봉우리**가 있습니다. 하루 전체 승차 중 18시대 한 시간에만 약 9.8%, 08시대에 약 8.6%가 몰립니다. 흥미로운 점은 퇴근 봉우리가 출근 봉우리보다 높고 더 넓게 퍼져 있다는 것입니다. 출근 시간은 거의 모든 사람이 비슷한 시각에 맞춰야 하지만, 퇴근 후에는 약속이나 쇼핑 때문에 귀가 시간이 흩어지기 때문으로 보입니다.
#
# 이번에는 역별 이용객 규모를 보겠습니다.

# In[ ]:


station_total = (
    station_hour.groupby("station")["monthly_riders"].sum()
    .sort_values(ascending=False)
)

fig, ax = plt.subplots(figsize=(9, 6))
top15 = station_total.head(15)[::-1] / 1e6
ax.barh(top15.index, top15.values, color="#4C72B0")
ax.set_xlabel("한 달 평균 승하차 인원 (백만 명)")
ax.set_title("이용객이 가장 많은 역 Top 15")
plt.show()

print(station_total.describe().round(0))


# 역별 규모 차이는 매우 큽니다. 위의 요약 통계를 보면 평균(약 96만 명)이 중앙값(약 66만 명)보다 훨씬 큰데, 이는 소수의 초대형 역이 평균을 끌어올리는 **right-skewed 분포**라는 뜻입니다. 이 점은 뒤에서 군집화를 할 때 중요합니다. 이용객 **수**를 그대로 쓰면 k-means가 "큰 역과 작은 역"으로만 나눌 것이기 때문입니다. 우리가 알고 싶은 것은 규모가 아니라 **하루 이용 패턴의 모양**입니다.
#
# 그렇다면 대표적인 주거지 역과 업무지 역의 패턴은 실제로 얼마나 다를까요?

# In[ ]:


def plot_station_profile(names, ax_row):
    """역 여러 개의 시간대별 승차/하차 패턴을 나란히 그린다."""
    for ax, name in zip(ax_row, names):
        d = (station_hour[station_hour["station"] == name]
             .pivot(index="hour", columns="direction", values="monthly_riders")
             .reindex(HOUR_ORDER))
        ax.bar(np.arange(24) - 0.2, d["승차"] / 1e3, width=0.4, label="승차")
        ax.bar(np.arange(24) + 0.2, d["하차"] / 1e3, width=0.4, label="하차")
        ax.set_title(name)
        ax.set_xticks(range(0, 24, 3))
        ax.set_xticklabels([f"{HOUR_ORDER[i]:02d}" for i in range(0, 24, 3)])
        ax.set_xlabel("시간대 (시)")
    ax_row[0].set_ylabel("한 달 평균 인원 (천 명)")
    ax_row[0].legend()


EXAMPLE_STATIONS = ["신림", "여의도"]
fig, axes = plt.subplots(1, 2, figsize=(13, 4), sharey=False)
plot_station_profile(EXAMPLE_STATIONS, axes)
plt.suptitle("주거지 역(신림) vs 업무지 역(여의도)", y=1.02)
plt.show()


# 두 역의 한 달 이용객 수는 약 400만 명으로 거의 같지만, 패턴은 **거울에 비친 것처럼 정반대**입니다.
#
# - **신림**: 아침 8시에 승차(파란색)가 크게 솟고, 저녁 18시 이후에 하차(주황색)가 많습니다. 아침에 집을 나서서 저녁에 돌아오는 사람들의 역입니다.
# - **여의도**: 아침 8시에 하차가 솟고, 저녁 17시와 18시에 승차가 많습니다. 출근해서 내리고, 퇴근하며 타는 사람들의 역입니다.
#
# 이 그래프가 이 튜토리얼의 핵심 아이디어입니다. **"몇 명이 이용하는가"가 아니라 "언제 타고 언제 내리는가"가 역의 성격을 드러냅니다.** 이제 이 아이디어를 516개 역 전체에 적용해 보겠습니다. 그 전에, 평일과 휴일의 차이부터 통계적으로 확인하겠습니다.

# <a id="sec4"></a>
#
# ## 4. Hypothesis testing: 평일과 휴일은 정말 다른가?
#
# 직관적으로는 출퇴근이 없는 휴일에 지하철 이용객이 줄어들 것 같습니다. 하지만 일부 역(관광지, 번화가)은 오히려 휴일에 붐빌 수도 있습니다. "평균적으로 차이가 있다"고 말하려면 이것이 우연히 생긴 차이가 아니라는 것을 **통계적으로 검정**해야 합니다.
#
# **가설 설정**
# - Null hypothesis H0: 역별 평일 하루 평균 이용객과 휴일 하루 평균 이용객의 차이는 평균적으로 0이다.
# - Alternative hypothesis H1: 차이는 0이 아니다 (two-tailed test).
# - Significance level: 0.05
#
# **검정 방법 선택**: 같은 역에서 평일 값과 휴일 값을 한 쌍으로 측정했기 때문에, 두 집단을 독립으로 보는 일반 t-test가 아니라 **paired t-test**를 사용합니다. 역마다 규모 차이가 매우 크기 때문에, 쌍으로 비교하면 이 차이가 상쇄되어 검정력이 훨씬 높아집니다. 또 앞에서 본 것처럼 이용객 분포가 치우쳐 있어 정규성 가정이 의심되므로, 비모수 검정인 **Wilcoxon signed-rank test**도 함께 실행합니다. 두 검정의 결론이 같다면 결과를 더 믿을 수 있습니다. 각 검정의 원리는 [scipy.stats.ttest_rel](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.ttest_rel.html)과 [scipy.stats.wilcoxon](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.wilcoxon.html) 문서에 정리되어 있습니다.
#
# 먼저 일별 데이터를 불러와서 날짜를 평일과 휴일로 나눕니다. 토요일과 일요일뿐 아니라 공휴일도 휴일로 분류하기 위해 [holidays](https://pypi.org/project/holidays/) 패키지의 한국 공휴일 달력을 사용했습니다.

# In[ ]:


# 일별 데이터: '시간대'가 없는 나머지 CSV (월별 파일 여러 개여도 하나로 합친다)
daily_paths = sorted(p for p in glob.glob(f"{DATA_DIR}/*.csv") if "승하차" in p and "시간대" not in p)
daily_raw = pd.concat([read_korean_csv(p) for p in daily_paths], ignore_index=True)
print(len(daily_paths), "개 파일,", daily_raw.shape)
daily_raw.head(3)


# In[ ]:


date_col = next(c for c in daily_raw.columns if "일자" in c and "사용" in c)
dstation_col = next(c for c in daily_raw.columns if "역" in c and "노선" not in c)
on_col = next(c for c in daily_raw.columns if "승차" in c)
off_col = next(c for c in daily_raw.columns if "하차" in c)

daily = pd.DataFrame({
    "date": pd.to_datetime(daily_raw[date_col].astype(str), format="%Y%m%d"),
    "station": daily_raw[dstation_col].map(clean_station_name),
    "riders": to_number(daily_raw[on_col]) + to_number(daily_raw[off_col]),
})
# 환승역은 노선별로 나뉘어 있으므로 (날짜, 역) 단위로 합친다
daily = daily.groupby(["date", "station"], as_index=False)["riders"].sum()

# 주말 + 공휴일을 '쉬는 날'로 분류 (공휴일은 holidays 패키지의 한국 달력 사용)
try:
    import holidays
    kr_holidays = holidays.KR(years=daily["date"].dt.year.unique().tolist())
    is_holiday = daily["date"].dt.date.map(lambda d: d in kr_holidays)
except ImportError:
    print("holidays 패키지가 없어 주말만 쉬는 날로 처리합니다 (pip install holidays)")
    is_holiday = False
daily["day_type"] = np.where((daily["date"].dt.day_of_week >= 5) | is_holiday, "휴일", "평일")

print("기간:", daily["date"].min().date(), "~", daily["date"].max().date())
print(daily.groupby("day_type")["date"].nunique().rename("일 수"))


# In[ ]:


# 역마다 평일 하루 평균, 휴일 하루 평균 승하차 인원
day_means = daily.pivot_table(index="station", columns="day_type",
                              values="riders", aggfunc="mean").dropna()
day_means = day_means[day_means["평일"] > 0]
day_means["weekend_ratio"] = day_means["휴일"] / day_means["평일"]

# Paired t-test: 같은 역의 평일 값과 휴일 값을 짝지어 비교
t_res = stats.ttest_rel(day_means["평일"], day_means["휴일"])
# 분포가 치우쳐 있을 수 있으므로 비모수 검정(Wilcoxon signed-rank)도 함께 확인
w_res = stats.wilcoxon(day_means["평일"], day_means["휴일"])

print(f"역 수: {len(day_means)}")
print(f"평일 평균 {day_means['평일'].mean():,.0f}명 vs 휴일 평균 {day_means['휴일'].mean():,.0f}명")
print(f"Paired t-test: t = {t_res.statistic:.2f}, p = {t_res.pvalue:.2e}")
print(f"Wilcoxon signed-rank: W = {w_res.statistic:,.0f}, p = {w_res.pvalue:.2e}")
print(f"휴일/평일 비율 중앙값: {day_means['weekend_ratio'].median():.2f}")


# In[ ]:


fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
lim = day_means[["평일", "휴일"]].max().max() / 1e3
axes[0].scatter(day_means["평일"] / 1e3, day_means["휴일"] / 1e3, alpha=0.5)
axes[0].plot([0, lim], [0, lim], "r--", label="평일 = 휴일")
axes[0].set_xlabel("평일 하루 평균 (천 명)")
axes[0].set_ylabel("휴일 하루 평균 (천 명)")
axes[0].set_title("역별 평일 vs 휴일 이용객")
axes[0].legend()

sns.histplot(day_means["weekend_ratio"], bins=40, ax=axes[1])
axes[1].axvline(1, color="red", ls="--")
axes[1].set_xlabel("휴일 / 평일 이용객 비율")
axes[1].set_title("휴일에 이용객이 얼마나 줄어드나")
plt.show()

print("휴일에 오히려 사람이 많아지는 역:")
print(day_means.sort_values("weekend_ratio", ascending=False)
      .head(8)[["평일", "휴일", "weekend_ratio"]].round(2))
print("\n휴일에 가장 많이 비는 역:")
print(day_means.sort_values("weekend_ratio")
      .head(8)[["평일", "휴일", "weekend_ratio"]].round(2))


# **검정 결과**: 528개 역에서 평일 하루 평균 이용객은 약 30,900명, 휴일은 약 20,900명이었습니다. Paired t-test의 p-value는 약 1.5 × 10⁻⁵⁷, Wilcoxon 검정의 p-value는 약 1.7 × 10⁻⁷⁸로 significance level 0.05보다 압도적으로 작습니다. 따라서 **null hypothesis를 reject**하고, 휴일에는 평일보다 지하철 이용객이 유의하게 적다고 결론 내릴 수 있습니다. 휴일/평일 비율의 중앙값은 0.65로, 전형적인 역은 휴일에 이용객이 약 3분의 1 줄어듭니다.
#
# 하지만 평균보다 더 흥미로운 것은 **역마다 반응이 다르다**는 점입니다. 오른쪽 히스토그램을 보면 비율이 넓게 퍼져 있습니다.
#
# - **휴일에 가장 많이 비는 역**: 가산디지털단지(0.29), 역삼(0.31), 국회의사당(0.34), 선릉(0.36)처럼 IT 단지, 오피스 밀집 지역, 관공서가 있는 역입니다. 평일 이용객의 70% 가까이가 직장인이라는 뜻입니다.
# - **휴일에 오히려 붐비는 역**: 경마공원(4.4배), 대공원(1.7배), 월드컵경기장(1.4배), 소요산과 대성리처럼 경기장, 놀이공원, 등산과 MT 명소가 있는 역입니다. (임진강, 운천처럼 하루 이용객이 수십 명인 역은 작은 변화에도 비율이 크게 흔들리므로 해석에서 제외하는 것이 좋습니다.)
#
# 즉 휴일/평일 비율은 그 자체로 **역의 성격을 보여 주는 지표**입니다. 이 지표는 뒤에서 군집화 결과를 검증할 때 다시 사용합니다.

# <a id="sec5"></a>
#
# ## 5. Feature engineering: 역의 "하루 패턴"을 숫자로 만들기
#
# 머신러닝 모델은 그래프를 볼 수 없으므로, 앞에서 눈으로 확인한 "패턴의 모양"을 숫자 벡터로 바꿔야 합니다. 이 과정을 **feature engineering**이라고 하며, 모델의 성능은 알고리즘보다 feature를 어떻게 만드느냐에 더 크게 좌우되는 경우가 많습니다.
#
# 여기서는 각 역에 대해 다음과 같은 40개의 feature를 만들었습니다.
#
# - **승차 비율 20개**: 그 역의 하루 승차 인원 중 05시, 06시, ..., 23시, 00시에 탄 사람의 비율
# - **하차 비율 20개**: 같은 방식으로 계산한 하차 비율
#
# 인원수 대신 **비율**을 쓰는 이유는 앞의 EDA에서 본 것처럼 역 규모의 차이를 없애고 **패턴의 모양만 비교**하기 위해서입니다. 이렇게 하면 하루 3만 명이 이용하는 작은 주거지 역과 30만 명이 이용하는 큰 주거지 역이 같은 패턴으로 인식됩니다. 04시와 01시부터 03시까지는 이용객이 거의 없어 잡음만 더하므로 제외했고, 한 달 평균 이용객이 3만 명 미만인 역도 비율이 불안정하므로 제외했습니다.
#
# 해석을 돕기 위해 몇 가지 요약 지표도 함께 만들었습니다. 가장 중요한 것은 **출근 지수(commute index)** 입니다.
#
# > 출근 지수 = (아침 7시부터 9시까지 하차 인원 − 승차 인원) / (하차 인원 + 승차 인원)
#
# 이 값은 −1부터 +1 사이에 있으며, −1에 가까우면 아침에 **타기만 하는 역**(주거지), +1에 가까우면 아침에 **내리기만 하는 역**(업무지)입니다.

# In[ ]:


# 1) 너무 한산한 역은 비율이 들쭉날쭉하므로 제외 (한 달 평균 승하차 3만 명 미만)
MIN_MONTHLY = 30_000
active_stations = station_total[station_total >= MIN_MONTHLY].index
print(f"분석 대상 역: {len(active_stations)} / {station_total.size}")

# 2) 시간대별 '비율' 만들기: 그 역 승차 인원 중 몇 %가 h시에 탔는가 (하차도 동일)
#    04시와 01~03시는 이용객이 거의 없어 제외하고 05시~24시(0시)만 사용
PROFILE_HOURS = list(range(5, 24)) + [0]
counts = (station_hour[station_hour["station"].isin(active_stations)]
          .pivot_table(index="station", columns=["direction", "hour"],
                       values="monthly_riders", aggfunc="sum")
          .fillna(0))
profile = pd.concat({
    d: counts[d][PROFILE_HOURS].div(counts[d][PROFILE_HOURS].sum(axis=1), axis=0)
    for d in ["승차", "하차"]
}, axis=1)
profile.columns = [f"{d}_{h:02d}" for d, h in profile.columns]
print("feature 수:", profile.shape[1])
profile.iloc[:5, :8].round(3)


# In[ ]:


# 3) 해석하기 쉬운 요약 지표 몇 가지
AM = ["07", "08"]   # 07~09시
PM = ["18", "19"]   # 18~20시
summary = pd.DataFrame(index=profile.index)
summary["am_on"] = profile[[f"승차_{h}" for h in AM]].sum(axis=1)    # 출근시간 승차 비율
summary["am_off"] = profile[[f"하차_{h}" for h in AM]].sum(axis=1)   # 출근시간 하차 비율
summary["pm_on"] = profile[[f"승차_{h}" for h in PM]].sum(axis=1)    # 퇴근시간 승차 비율
summary["night_on"] = profile[["승차_22", "승차_23", "승차_00"]].sum(axis=1)  # 밤 10시 이후 승차 비율

# 출근 지수: 아침 07~09시에 '내리는 사람'과 '타는 사람'의 차이 (-1 = 타기만, +1 = 내리기만)
am_on_cnt = counts["승차"][[7, 8]].sum(axis=1)
am_off_cnt = counts["하차"][[7, 8]].sum(axis=1)
summary["commute_index"] = (am_off_cnt - am_on_cnt) / (am_off_cnt + am_on_cnt)
summary["log_total"] = np.log10(station_total[summary.index])

summary.sort_values("commute_index").iloc[[0, 1, 2, 3, 4, -5, -4, -3, -2, -1]].round(3)


# In[ ]:


fig, ax = plt.subplots(figsize=(10, 4))
sns.histplot(summary["commute_index"], bins=40, ax=ax)
ax.axvline(0, color="red", ls="--")
ax.set_xlabel("출근 지수 (← 아침에 타는 역 | 아침에 내리는 역 →)")
ax.set_title("역별 출근 지수 분포")
plt.show()


# 출근 지수의 극단을 보면 장암, 계양, 까치산처럼 서울 외곽과 경계 지역의 주거지 역이 −0.8 정도이고, 종각, 시청, 광화문, 여의도처럼 도심과 여의도 업무지구의 역이 +0.9에 가깝습니다. 분포는 −0.8부터 +0.9까지 넓게 이어져 있어서, 역의 성격이 "주거지 아니면 업무지"라는 두 가지로 깔끔하게 나뉘기보다는 **연속적인 스펙트럼**에 가깝다는 것을 알 수 있습니다.
#
# <a id="sec6"></a>
#
# ## 6. K-means clustering: 비슷한 역끼리 묶기
#
# 이제 40개 feature를 사용해 비슷한 패턴의 역끼리 묶어 보겠습니다. [k-means](https://scikit-learn.org/stable/modules/clustering.html#k-means)는 가장 널리 쓰이는 군집화 알고리즘으로, 다음 두 단계를 반복합니다.
#
# 1. 각 역을 가장 가까운 군집 중심(centroid)에 배정합니다.
# 2. 각 군집에 속한 역들의 평균으로 중심을 다시 계산합니다.
#
# 배정이 더 이상 바뀌지 않으면 멈춥니다. 결과는 처음 중심을 어디에 두느냐에 따라 달라질 수 있으므로 `n_init`으로 여러 번 실행해 가장 좋은 결과를 고르고, `random_state`를 고정해 결과를 재현할 수 있게 했습니다. 모든 feature가 같은 단위(비율)이므로 별도의 standardization은 하지 않았습니다. 오히려 standardization을 하면 이용객이 거의 없는 새벽 시간대의 작은 차이가 출퇴근 시간대만큼 크게 반영되는 문제가 생깁니다.
#
# k-means의 가장 큰 숙제는 **군집 수 k를 미리 정해야 한다**는 것입니다. 이를 위해 두 가지 기준을 확인합니다.
#
# - **Elbow method**: k를 늘리면 군집 내 거리의 합(inertia)은 항상 줄어듭니다. 줄어드는 속도가 급격히 느려지는 "팔꿈치" 지점이 적당한 k입니다.
# - **Silhouette score**: 각 역이 자기 군집에는 얼마나 가깝고 다른 군집과는 얼마나 먼지를 −1부터 1 사이로 나타냅니다. 높을수록 군집이 잘 분리된 것입니다. 자세한 설명은 [scikit-learn 문서](https://scikit-learn.org/stable/modules/clustering.html#silhouette-coefficient)를 참고하세요.

# In[ ]:


X = profile.values   # 모든 feature가 '비율'이라 단위가 같으므로 별도 표준화 없이 사용

ks = range(2, 9)
inertias, silhouettes = [], []
for k in ks:
    km = KMeans(n_clusters=k, n_init=20, random_state=RANDOM_STATE).fit(X)
    inertias.append(km.inertia_)
    silhouettes.append(silhouette_score(X, km.labels_))

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].plot(list(ks), inertias, marker="o")
axes[0].set_title("Elbow method (inertia)")
axes[0].set_xlabel("k")
axes[1].plot(list(ks), silhouettes, marker="o", color="darkorange")
axes[1].set_title("Silhouette score")
axes[1].set_xlabel("k")
plt.show()

for k, s in zip(ks, silhouettes):
    print(f"k = {k}: silhouette = {s:.3f}")


# **k를 어떻게 정할까?** Silhouette score는 k = 2일 때 0.45로 가장 높고, k = 4부터 8까지는 0.24 정도로 거의 같습니다. 숫자만 보면 k = 2가 최선이지만, k = 2는 "아침에 타는 역"과 "아침에 내리는 역"이라는, 출근 지수 하나로도 알 수 있는 당연한 구분만 해 줍니다. 앞에서 출근 지수의 분포가 연속적이었던 것을 떠올리면, 군집 사이의 경계가 뚜렷하지 않아 silhouette score가 낮은 것은 자연스러운 일입니다.
#
# 그래서 이 튜토리얼에서는 elbow 그래프에서 감소 속도가 느려지기 시작하는 **k = 4**를 선택했습니다. k = 4부터 8까지 silhouette score가 거의 같다면, **해석하기 쉬운 가장 작은 k**를 고르는 것이 합리적입니다. 이처럼 군집 수 선택은 통계 지표만으로 정해지지 않으며, **도메인 지식과 해석 가능성**을 함께 고려해야 한다는 점을 기억해 두세요. 군집 번호는 출근 지수가 낮은 순서(주거지에 가까운 순서)로 다시 매겼습니다.

# In[ ]:


K = 4
kmeans = KMeans(n_clusters=K, n_init=50, random_state=RANDOM_STATE).fit(X)
summary["cluster"] = kmeans.labels_

# 군집 번호는 임의이므로, 출근 지수가 낮은 순서(주거 → 업무)로 번호를 다시 매긴다
order = summary.groupby("cluster")["commute_index"].mean().sort_values().index
relabel = {old: new for new, old in enumerate(order)}
summary["cluster"] = summary["cluster"].map(relabel)

# 아래 결과(시간대 패턴, 대표 역, 휴일 비율)를 보고 붙인 군집 이름
CLUSTER_NAMES = {0: "주거형", 1: "주거·환승 혼합형", 2: "번화가·거점형", 3: "업무형"}

cluster_stats = summary.groupby("cluster").agg(
    역_수=("commute_index", "size"),
    출근지수=("commute_index", "mean"),
    아침승차비율=("am_on", "mean"),
    아침하차비율=("am_off", "mean"),
    저녁승차비율=("pm_on", "mean"),
    심야승차비율=("night_on", "mean"),
)
cluster_stats.round(3)


# In[ ]:


# 군집별 대표 역: 이용객이 많은 순으로 8개
for c in range(K):
    members = summary.index[summary["cluster"] == c]
    top = station_total[members].sort_values(ascending=False).head(8).index.tolist()
    print(f"군집 {c} {CLUSTER_NAMES[c]} ({len(members)}개 역): {', '.join(top)}")


# In[ ]:


# 군집별 평균 시간대 패턴 (승차 / 하차)
fig, axes = plt.subplots(1, 2, figsize=(14, 4.5), sharey=True)
palette = sns.color_palette("tab10", K)
for c in range(K):
    mean_profile = profile[summary["cluster"] == c].mean()
    for ax, d in zip(axes, ["승차", "하차"]):
        ax.plot(range(len(PROFILE_HOURS)),
                mean_profile[[f"{d}_{h:02d}" for h in PROFILE_HOURS]],
                marker="o", ms=3, color=palette[c], label=f"{c}: {CLUSTER_NAMES[c]}")
for ax, d in zip(axes, ["승차", "하차"]):
    ax.set_xticks(range(len(PROFILE_HOURS)))
    ax.set_xticklabels([f"{h:02d}" for h in PROFILE_HOURS])
    ax.set_title(f"군집별 평균 {d} 패턴")
    ax.set_xlabel("시간대 (시)")
axes[0].set_ylabel("하루 중 해당 시간 비율")
axes[0].legend()
plt.show()


# ### 네 개의 군집 해석하기
#
# 위의 표와 대표 역, 평균 패턴 그래프를 함께 보면 네 군집의 성격이 뚜렷하게 드러납니다.
#
# | 군집 | 이름 | 역 수 | 특징 | 대표 역 |
# |---|---|---|---|---|
# | 0 | **주거형** | 171 | 아침 7시와 8시에 하루 승차의 28%가 집중되고, 저녁에 하차가 많음 | 신림, 연신내, 수유, 쌍문, 화곡, 까치산 |
# | 1 | **주거·환승 혼합형** | 179 | 주거형과 비슷하지만 봉우리가 낮고, 낮 시간 이용이 고름 | 사당, 신도림, 서울대입구, 노원, 천호, 왕십리 |
# | 2 | **번화가·거점형** | 100 | 출퇴근 봉우리가 약하고, 낮부터 저녁까지 승하차가 고르게 많음 | 서울역, 잠실, 홍대입구, 고속터미널, 건대입구, 용산 |
# | 3 | **업무형** | 66 | 아침 8시 하차와 저녁 18시 승차가 극단적으로 높음 | 강남, 선릉, 여의도, 가산디지털단지, 을지로입구, 시청 |
#
# 특히 군집별 평균 패턴 그래프에서 업무형(빨간색)은 아침 8시 한 시간에만 하루 하차의 20% 가까이가 몰립니다. 주거형(파란색)은 정확히 반대로 아침 7시와 8시에 승차가 몰립니다. 번화가·거점형(초록색)은 출퇴근 봉우리가 낮고 오후 내내 이용이 이어지는데, 이는 쇼핑, 관광, 장거리 기차와 버스 환승처럼 **출퇴근이 아닌 목적의 이동**이 많기 때문입니다.
#
# 군집 1이 흥미롭습니다. 사당, 신도림, 노원, 왕십리는 모두 **여러 노선이 만나는 대형 환승역이면서 주변에 큰 주거지가 있는 역**입니다. 출근길에 집 근처에서 타는 사람과 다른 노선에서 갈아타기 위해 내렸다 타는 사람이 섞이면서, 주거형 패턴이 희석된 것으로 해석할 수 있습니다.

# ### k = 2였다면 어떻게 나뉘었을까?
#
# 앞에서 silhouette score만 보면 k = 2가 가장 좋았습니다. k = 4를 고른 이유를 말로만 설명하지 않고 직접 확인해 보겠습니다. 아래 코드는 k = 2로 다시 군집화한 뒤, 그 결과를 k = 4 군집과 교차표로 비교합니다.

# In[ ]:


km2 = KMeans(n_clusters=2, n_init=50, random_state=RANDOM_STATE).fit(X)
k2_labels = pd.Series(km2.labels_, index=summary.index)
# 출근 지수가 낮은 군집을 0번으로 맞춘다
if summary.groupby(k2_labels)["commute_index"].mean().idxmin() != 0:
    k2_labels = 1 - k2_labels

compare = pd.crosstab(summary["cluster"].map(CLUSTER_NAMES), k2_labels.map({0: "k2-A", 1: "k2-B"}),
                      rownames=["k = 4 군집"], colnames=["k = 2 군집"])
compare = compare.loc[[CLUSTER_NAMES[c] for c in range(K)]]
print(compare, "\n")
for g in [0, 1]:
    members = summary.index[k2_labels == g]
    top = station_total[members].sort_values(ascending=False).head(8).index.tolist()
    print(f"k2-{'AB'[g]} ({len(members)}개 역, 평균 출근 지수 {summary.loc[members, 'commute_index'].mean():.2f}): {', '.join(top)}")

# 결과는 예상대로입니다. k = 2는 역을 **출근 지수가 낮은 350개 역(k2-A)**과 **높은 166개 역(k2-B)**으로 나눌 뿐입니다. 교차표를 보면 k2-A는 주거형과 혼합형을 거의 그대로 합친 것이고, k2-B는 번화가·거점형과 업무형을 합친 것입니다. k = 4 군집은 k = 2 군집을 거의 그대로 한 번 더 쪼갠 구조여서 (경계에 있는 20개 역만 예외), 두 결과가 서로 모순되지 않습니다.
#
# 문제는 k2-B 안에 **강남, 선릉, 여의도 같은 업무지구와 홍대입구, 잠실, 서울역 같은 번화가·교통 거점이 한데 섞여 있다**는 점입니다. 둘 다 "아침에 사람이 내리는 역"이라는 공통점은 있지만, 성격은 전혀 다릅니다. 실제로 8절에서 보겠지만, 휴일/평일 이용 비율의 중앙값은 업무형이 0.52, 번화가·거점형이 0.77로 네 군집 중 가장 차이가 큰 두 군집입니다. k = 2는 이 둘을 같은 군집으로 묶어 버립니다.
#
# 정리하면, silhouette score가 높다는 것은 "경계가 깔끔하다"는 뜻이지 "의미 있는 구분을 많이 담고 있다"는 뜻은 아닙니다. k = 2의 높은 점수는 출근 지수 축 하나로 나뉘는 큰 구분이 뚜렷하다는 사실을 반영할 뿐이고, 이 튜토리얼의 질문(역마다 성격이 어떻게 다른가)에 답하려면 그 안을 한 단계 더 나눈 k = 4가 더 쓸모 있습니다.

# <a id="sec7"></a>
#
# ## 7. PCA: 40차원을 2차원 지도로
#
# 군집화는 40차원 공간에서 이루어졌기 때문에 결과를 직접 눈으로 볼 수 없습니다. [Principal Component Analysis (PCA)](https://scikit-learn.org/stable/modules/decomposition.html#pca)는 데이터의 분산을 가장 많이 설명하는 방향(principal component)을 찾아, 고차원 데이터를 정보 손실을 최소화하면서 저차원으로 줄여 줍니다. 여기서는 40개 feature를 두 개의 축으로 줄여 역들을 평면 위에 찍어 보겠습니다.

# In[ ]:


pca = PCA(n_components=2, random_state=RANDOM_STATE)
pcs = pca.fit_transform(X)
summary["PC1"], summary["PC2"] = pcs[:, 0], pcs[:, 1]
print("설명된 분산 비율:", pca.explained_variance_ratio_.round(3),
      "/ 합계:", pca.explained_variance_ratio_.sum().round(3))

fig, ax = plt.subplots(figsize=(10, 7))
for c in range(K):
    part = summary[summary["cluster"] == c]
    ax.scatter(part["PC1"], part["PC2"], s=25, alpha=0.7, color=palette[c],
               label=f"{c}: {CLUSTER_NAMES[c]}")

# 잘 알려진 역 몇 개에 이름 붙이기
LABEL_STATIONS = ["강남", "여의도", "신림", "노원", "홍대입구", "잠실", "서울역",
                  "가산디지털단지", "을지로입구", "광화문", "수유", "까치산", "명동", "이태원"]
for name in LABEL_STATIONS:
    if name in summary.index:
        ax.annotate(name, (summary.loc[name, "PC1"], summary.loc[name, "PC2"]),
                    fontsize=9, xytext=(4, 4), textcoords="offset points")
ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]:.0%})")
ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]:.0%})")
ax.set_title("PCA로 본 서울 지하철역 지도")
ax.legend()
plt.show()


# In[ ]:


# PC1, PC2가 무엇을 뜻하는지: 각 feature의 가중치(loading)가 큰 것부터 확인
loadings = pd.DataFrame(pca.components_.T, index=profile.columns, columns=["PC1", "PC2"])
for pc in ["PC1", "PC2"]:
    s = loadings[pc].sort_values()
    print(f"{pc} 음(-)의 방향:", ", ".join(s.index[:4]))
    print(f"{pc} 양(+)의 방향:", ", ".join(s.index[-4:]), "\n")

print("PC1과 출근 지수의 상관계수:",
      round(np.corrcoef(summary["PC1"], summary["commute_index"])[0, 1], 3))


# **단 두 개의 축으로 전체 분산의 약 80%를 설명합니다** (PC1 68%, PC2 12%). 40개의 숫자로 표현했던 역의 패턴이 사실상 두 개의 숫자로 요약된다는 뜻입니다.
#
# - **PC1 (가로축)**: 음(−)의 방향은 "아침 7시와 8시 승차, 저녁 18시와 19시 하차", 양(+)의 방향은 "아침 8시와 9시 하차, 저녁 17시와 18시 승차"입니다. 즉 PC1은 **주거지와 업무지를 가르는 축**이며, 우리가 직접 정의한 출근 지수와의 상관계수가 0.98에 달합니다. PCA가 label 없이 스스로 찾은 가장 중요한 축이 사람의 직관과 거의 정확히 일치한다는 점이 인상적입니다.
# - **PC2 (세로축)**: 음(−)의 방향은 "오전 10시부터 12시 하차와 오후 승차", 양(+)의 방향은 "출퇴근 시간 승하차"입니다. 즉 PC2는 **출퇴근 중심의 역인지, 낮 시간 활동이 많은 역인지**를 나타냅니다. 홍대입구, 명동, 이태원 같은 번화가가 아래쪽에, 가산디지털단지와 여의도 같은 순수 업무지구가 위쪽에 있는 것이 그 증거입니다.
#
# 지도에서 군집들이 PC1 축을 따라 왼쪽부터 주거형, 혼합형, 거점형과 업무형 순으로 늘어서 있습니다. 군집 사이에 뚜렷한 빈틈 없이 이어져 있다는 점은 앞에서 silhouette score가 낮았던 이유를 시각적으로 보여 줍니다.

# <a id="sec8"></a>
#
# ## 8. 군집 검증: 다른 데이터로 확인하기
#
# Unsupervised learning의 결과는 "정답"과 비교할 수 없기 때문에, 그럴듯해 보인다고 바로 믿으면 안 됩니다. 좋은 검증 방법은 **군집화에 사용하지 않은 다른 데이터**로 군집이 의미 있는 차이를 보이는지 확인하는 것입니다.
#
# 군집화에는 시간대별 데이터만 사용했고, 일별 데이터의 휴일/평일 비율은 전혀 사용하지 않았습니다. 만약 군집이 실제 역의 성격을 반영한다면, 업무형 역은 휴일에 크게 비고 번화가·거점형 역은 덜 빌 것입니다. 이를 검정합니다.
#
# - H0: 네 군집의 휴일/평일 비율 평균은 모두 같다.
# - H1: 적어도 한 군집의 평균은 다르다.
#
# 세 집단 이상의 평균을 비교하므로 [one-way ANOVA](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.f_oneway.html)를 사용하고, 비율 분포가 치우쳐 있을 수 있으므로 비모수 대안인 [Kruskal-Wallis test](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.kruskal.html)도 함께 확인합니다.

# In[ ]:


# 일별 데이터에서 구한 휴일/평일 비율을 군집 정보와 합친다 (역 이름 기준 inner join)
merged = summary.join(day_means[["weekend_ratio"]], how="inner")
print(f"두 데이터에 모두 있는 역: {len(merged)} / {len(summary)}")

groups = [g["weekend_ratio"].values for _, g in merged.groupby("cluster")]
anova = stats.f_oneway(*groups)
kruskal = stats.kruskal(*groups)
print(f"One-way ANOVA: F = {anova.statistic:.2f}, p = {anova.pvalue:.2e}")
print(f"Kruskal-Wallis: H = {kruskal.statistic:.2f}, p = {kruskal.pvalue:.2e}")
print(merged.groupby("cluster")["weekend_ratio"].describe()[["count", "mean", "50%"]].round(2))

fig, ax = plt.subplots(figsize=(8, 4.5))
sns.boxplot(data=merged, x="cluster", y="weekend_ratio", hue="cluster",
            palette=palette, legend=False, ax=ax)
ax.axhline(1, color="red", ls="--")
ax.set_xticks(range(K))
ax.set_xticklabels([f"{c}: {CLUSTER_NAMES[c]}" for c in range(K)])
ax.set_xlabel("군집")
ax.set_ylabel("휴일 / 평일 이용객 비율")
ax.set_title("군집별 휴일 이용 변화")
plt.show()


# ANOVA의 p-value는 약 1.7 × 10⁻¹⁰, Kruskal-Wallis의 p-value는 약 6.7 × 10⁻¹⁹로 둘 다 significance level 0.05보다 훨씬 작습니다. 따라서 **null hypothesis를 reject**하고, 군집에 따라 휴일 이용 변화가 유의하게 다르다고 결론 내립니다.
#
# 결과는 예상과 정확히 들어맞습니다.
#
# - **업무형**: 휴일/평일 비율 중앙값 0.52. 휴일에 이용객이 거의 절반으로 줄어듭니다.
# - **주거형**: 0.62
# - **주거·환승 혼합형**: 0.66
# - **번화가·거점형**: 0.77. 휴일에도 이용객이 가장 적게 줄어듭니다.
#
# **시간대 패턴만으로 만든 군집이, 전혀 다른 데이터인 요일별 이용 변화까지 설명한다**는 것은 군집이 우연히 만들어진 것이 아니라 역의 실제 성격을 포착했다는 강력한 증거입니다.

# ### 외부 데이터로 확인하기: 역 주변에는 정말 직장이 많을까?
#
# 휴일 비율 검증은 설득력이 있지만, 결국 같은 지하철 데이터에서 나온 숫자입니다. 그렇다면 "업무형", "주거형"이라는 **이름 자체**가 맞는지는 지하철과 전혀 관계없는 데이터로 확인해야 합니다. 업무형 역 주변에는 직장이 많고, 주거형 역 주변에는 사는 사람이 많아야 합니다.
#
# 이를 위해 서울 열린데이터광장의 데이터 세 가지와 행정동 경계 지도를 추가로 사용합니다.
#
# - [서울시 역사마스터 정보](https://data.seoul.go.kr/dataList/OA-21232/S/1/datasetView.do): 역마다 위도와 경도
# - [서울시 사업체현황(산업대분류별/동별) 통계](https://data.seoul.go.kr/dataList/datasetList.do?searchValue=%EC%82%AC%EC%97%85%EC%B2%B4%ED%98%84%ED%99%A9): 행정동마다 일하는 사람 수(종사자 수, 2024년)
# - [서울시 주민등록인구(동별) 통계](https://data.seoul.go.kr/dataList/datasetList.do?searchValue=%EC%A3%BC%EB%AF%BC%EB%93%B1%EB%A1%9D%EC%9D%B8%EA%B5%AC): 행정동마다 사는 사람 수(2026년 3분기)
# - [행정동 경계 GeoJSON (vuski/admdongkor)](https://github.com/vuski/admdongkor): 역 좌표가 어느 동 안에 있는지 판정하는 데 사용합니다. 서울 부분만 잘라 `data/seoul_hangjeongdong.geojson`으로 저장했습니다.
#
# 각 역이 속한 행정동에서 **"종사자 수 ÷ 거주 인구"**를 계산합니다. 이 값이 1보다 크면 그 동에는 사는 사람보다 일하는 사람이 더 많다는 뜻입니다. 동마다 값의 차이가 수백 배까지 나기 때문에 log10 척도로 비교합니다.

# In[ ]:


import io
import json
from matplotlib.path import Path as MplPath


def read_stat_csv(path):
    """서울시 통계 CSV를 읽는다. 내려받은 파일의 마지막 줄 따옴표가 잘려 있는 경우를 보정한다."""
    text = open(path, encoding="utf-8-sig").read().rstrip()
    if text.count('"') % 2 == 1:
        text += '"'
    return pd.read_csv(io.StringIO(text), index_col=False)


def add_gu(df):
    """'동별' 열은 구 이름 다음에 그 구의 동들이 오는 순서이므로, 구 이름을 앞으로 채워 넣는다."""
    df = df.copy()
    is_gu = df["동별"].str.endswith("구") & (df["동별"] != "합계")
    df["구"] = df["동별"].where(is_gu).ffill()
    return df[~is_gu & (df["동별"] != "합계")]


# 1) 행정동별 거주 인구와 종사자 수
pop = read_stat_csv(f"{DATA_DIR}/주민등록인구(동별).csv")
pop = add_gu(pop[pop["각세별"] == "합계"])
pop["인구"] = to_number(pop.iloc[:, 4])

biz = read_stat_csv(f"{DATA_DIR}/사업체현황(산업대분류별_동별).csv")
biz = add_gu(biz[(biz["산업대분류별"] == "합계") & (biz["구분별"] == "종사자수")])
biz["종사자"] = to_number(biz.iloc[:, 5])

dong = pop[["구", "동별", "인구"]].merge(biz[["구", "동별", "종사자"]], on=["구", "동별"], how="inner")
dong["key"] = dong["구"] + " " + dong["동별"]
print(f"인구와 종사자 수가 모두 있는 행정동: {len(dong)}개")

# 2) 행정동 경계: 동마다 다각형 목록을 만든다
geo = json.load(open(f"{DATA_DIR}/seoul_hangjeongdong.geojson", encoding="utf-8"))
polygons = []
for f in geo["features"]:
    gu, dname = f["properties"]["adm_nm"].split()[1:3]
    for poly in f["geometry"]["coordinates"]:          # MultiPolygon
        polygons.append((f"{gu} {dname}", MplPath(np.array(poly[0]))))

# 3) 역 좌표 → 행정동 (point-in-polygon)
master = pd.read_csv(f"{DATA_DIR}/서울시 역사마스터 정보.csv", encoding="cp949")
master["station"] = master["역사명"].map(clean_station_name)


def find_dong(lon, lat):
    for key, path in polygons:
        if path.contains_point((lon, lat)):
            return key
    return None   # 서울 밖


master["dong_key"] = [find_dong(lon, lat) for lon, lat in zip(master["경도"], master["위도"])]
# 같은 이름의 역이 여러 노선에 있으면 서울 안에 있는 좌표 중 가장 많이 나온 동을 쓴다
station_dong = (master.dropna(subset=["dong_key"])
                .groupby("station")["dong_key"].agg(lambda s: s.mode()[0]))
print(f"행정동을 찾은 역: {summary.index.isin(station_dong.index).sum()} / {len(summary)}")

# In[ ]:


# 4) 역마다 "종사자 수 ÷ 거주 인구"를 붙이고 군집별로 비교한다
station_dong_norm = station_dong.str.replace("·", ".", regex=False)   # 경계 파일은 "종로1·2·3·4가동"처럼 가운뎃점을 쓴다
ratio = dong.set_index("key").eval("종사자 / 인구")
ext = summary[["cluster"]].join(station_dong_norm.rename("dong_key"), how="inner")
ext["job_ratio"] = ext["dong_key"].map(ratio)
unmatched = ext["job_ratio"].isna().sum()
ext = ext.dropna(subset=["job_ratio"])
ext["log_job_ratio"] = np.log10(ext["job_ratio"])
print(f"분석에 쓴 역: {len(ext)}개 (동 이름이 통계와 맞지 않아 빠진 역 {unmatched}개)")

groups = [g["log_job_ratio"].values for _, g in ext.groupby("cluster")]
kw_ext = stats.kruskal(*groups)
print(f"Kruskal-Wallis: H = {kw_ext.statistic:.2f}, p = {kw_ext.pvalue:.2e}\n")
table = ext.groupby("cluster")["job_ratio"].agg(["count", "median"]).round(2)
table.index = [CLUSTER_NAMES[c] for c in table.index]
print(table, "\n")

# 업무형과 주거형만 따로 비교 (Mann-Whitney U test)
mw = stats.mannwhitneyu(ext.loc[ext["cluster"] == 3, "log_job_ratio"],
                        ext.loc[ext["cluster"] == 0, "log_job_ratio"], alternative="greater")
print(f"업무형 > 주거형 (Mann-Whitney U, 단측): p = {mw.pvalue:.2e}")

fig, ax = plt.subplots(figsize=(8, 4.5))
sns.boxplot(data=ext, x="cluster", y="log_job_ratio", hue="cluster",
            palette=palette, legend=False, ax=ax)
ax.axhline(0, color="red", ls="--")   # 종사자 수 = 거주 인구
ax.set_xticks(range(K))
ax.set_xticklabels([f"{c}: {CLUSTER_NAMES[c]}" for c in range(K)])
ax.set_xlabel("군집")
ax.set_ylabel("log10(종사자 수 / 거주 인구)")
ax.set_title("역이 속한 행정동의 직장 밀도")
plt.show()

# 분석한 516개 역 가운데 약 210개는 경부선, 경원선, 수인선처럼 **서울 밖**(수원, 인천, 의정부 등)에 있는 역이어서 서울 행정동 통계와 연결할 수 없습니다. 그래서 서울 안에 있는 301개 역만으로 비교했습니다.
#
# 결과는 군집 이름을 강하게 뒷받침합니다.
#
# - **업무형** 역이 속한 동은 종사자 수가 거주 인구의 **약 2.9배**(중앙값)입니다. 사는 사람보다 일하는 사람이 세 배 가까이 많은 동네라는 뜻입니다.
# - **번화가·거점형**은 0.90으로, 일하는 사람과 사는 사람이 비슷합니다. 상업 시설과 주거가 섞인 지역이라는 해석과 맞습니다.
# - **주거·환승 혼합형**은 0.41, **주거형**은 0.27입니다. 주거형 역 주변에는 일하는 사람 1명당 사는 사람이 약 4명입니다.
#
# 네 군집의 순서가 출근 지수의 순서와 정확히 같고, Kruskal-Wallis test의 p-value는 약 5.5 × 10⁻³¹로 매우 작습니다. 업무형과 주거형만 비교한 단측 [Mann-Whitney U test](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.mannwhitneyu.html)에서도 p-value가 약 9 × 10⁻²⁴입니다. 따라서 null hypothesis를 reject하고, **업무형 역 주변에는 실제로 직장이 훨씬 많다**고 결론 내립니다.
#
# 이 검증이 중요한 이유는 사용한 데이터가 지하철과 전혀 관계없는 행정 통계이기 때문입니다. 교통카드 기록에서 찾은 패턴이 사업체 조사와 주민등록 통계라는 독립된 출처와 일치한다는 것은, 군집 이름이 단지 역 이름을 보고 붙인 인상이 아니라 실제 도시 구조를 반영한다는 근거가 됩니다.
#
# 다만 한계도 있습니다. 행정동 경계는 역 주변 생활권과 정확히 일치하지 않습니다. 동 경계 근처에 있는 역은 실제 이용객이 오가는 범위의 절반만 반영될 수 있습니다. 역 반경 500m 안의 사업체와 인구를 집계하면 더 정확한 비교가 가능할 것입니다.

# <a id="sec9"></a>
#
# ## 9. Decision tree: 군집을 간단한 규칙으로 설명하기
#
# k-means의 결과는 "이 역은 군집 3"이라는 번호만 알려 줄 뿐, **왜** 그 군집인지는 말해 주지 않습니다. 이 결과를 다른 사람에게 설명하려면 사람이 이해할 수 있는 규칙이 필요합니다. 이를 위해 **supervised learning** 모델인 [decision tree](https://scikit-learn.org/stable/modules/tree.html)를 사용합니다. k-means가 만든 군집을 label로 삼고, 해석하기 쉬운 6개의 요약 지표(아침 승차 비율, 아침 하차 비율, 저녁 승차 비율, 심야 승차 비율, 이용객 규모, 휴일/평일 비율)로 이 label을 예측하게 합니다.
#
# Decision tree는 매 단계에서 information gain(또는 Gini impurity 감소)이 가장 큰 질문을 골라 데이터를 둘로 나눕니다. 나무가 깊어질수록 training data는 더 잘 맞추지만, 너무 깊으면 overfitting이 생기고 해석도 어려워집니다. 그래서 `max_depth`를 1부터 5까지 바꿔 가며 **5-fold cross-validation** accuracy를 비교했습니다.

# In[ ]:


FEATURES = ["am_on", "am_off", "pm_on", "night_on", "log_total", "weekend_ratio"]
X_tree = merged[FEATURES]
y_tree = merged["cluster"]

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
for depth in [1, 2, 3, 4, 5]:
    tree = DecisionTreeClassifier(max_depth=depth, random_state=RANDOM_STATE)
    acc = cross_val_score(tree, X_tree, y_tree, cv=cv)
    print(f"max_depth = {depth}: 5-fold CV accuracy = {acc.mean():.3f} ± {acc.std(ddof=1) / np.sqrt(5):.3f}")


# In[ ]:


final_tree = DecisionTreeClassifier(max_depth=3, random_state=RANDOM_STATE).fit(X_tree, y_tree)

fig, ax = plt.subplots(figsize=(16, 7))
plot_tree(final_tree, feature_names=FEATURES, class_names=[CLUSTER_NAMES[c] for c in range(K)],
          filled=True, rounded=True, fontsize=9, ax=ax)
plt.title("군집을 설명하는 decision tree (max_depth = 3)")
plt.show()

importance = pd.Series(final_tree.feature_importances_, index=FEATURES).sort_values(ascending=False)
print("Feature importance:\n", importance.round(3), sep="")

# 같은 나무를 텍스트 규칙으로 출력 (위 그림이 작게 보일 때 참고)
print("\n" + export_text(final_tree, feature_names=FEATURES, decimals=3))


# **결과 해석**: 깊이가 3일 때 5-fold CV accuracy가 약 87%이고, 깊이를 4나 5로 늘려도 1–2%p밖에 오르지 않습니다. 그래서 해석이 쉬운 깊이 3을 최종 모델로 골랐습니다. 질문 세 개만으로 k-means 군집을 10개 중 9개 가깝게 맞힐 수 있다는 뜻입니다.
#
# Feature importance를 보면 **아침 7시부터 9시 승차 비율(am_on)이 약 72%, 저녁 18시부터 20시 승차 비율(pm_on)이 약 27%** 로 거의 전부를 차지합니다. 위의 나무를 위에서부터 읽으면 다음과 같은 간단한 규칙이 됩니다.
#
# 1. 하루 승차의 **23% 이상이 아침 7시부터 9시 사이**에 일어나면 거의 모두 **주거형**입니다.
# 2. 그 비율이 16%에서 23% 사이면 대부분 **주거·환승 혼합형**입니다.
# 3. 아침 승차 비율이 16%보다 낮은 역 중에서 **저녁 18시부터 20시 승차가 21%를 넘으면 업무형**, 그렇지 않으면 낮 시간 활동이 많은 **번화가·거점형**입니다.
#
# 즉 서울 지하철역의 성격은 결국 **"아침에 몇 %가 타는가"와 "저녁에 몇 %가 타는가"라는 두 개의 숫자**로 대부분 설명됩니다. 이는 PCA에서 PC1이 주거와 업무를 가르는 축이었던 것과도 일관된 결과입니다. 이용객 규모(log_total)와 휴일 비율(weekend_ratio)은 tree에서 전혀 쓰이지 않았는데, 이는 군집이 **규모가 아니라 패턴으로** 만들어졌다는 우리의 설계 의도가 제대로 작동했다는 뜻이기도 합니다.

# <a id="sec10"></a>
#
# ## 10. 결론: 데이터로 본 서울
#
# 이 튜토리얼에서는 서울 지하철의 교통카드 기록만으로 516개 역의 성격을 분석했습니다. 알게 된 점을 정리하면 다음과 같습니다.
#
# 1. **역의 성격은 규모가 아니라 "언제 타고 언제 내리는가"에 있다.** 한 달 이용객이 비슷한 신림과 여의도는 시간대 패턴이 정반대였습니다.
# 2. **서울의 역은 네 가지 유형으로 나눌 수 있다.** 주거형(171개), 주거·환승 혼합형(179개), 번화가·거점형(100개), 업무형(66개)입니다. 업무형 역은 전체의 13%에 불과하지만, 강남, 여의도, 종로와 시청 일대 도심, 성수, 가산디지털단지처럼 소수의 지역에 모여 출근 시간마다 서울 곳곳의 사람들을 끌어들입니다.
# 3. **이 구분은 다른 데이터로도 확인된다.** 휴일에는 지하철 이용객이 유의하게 줄어들며(paired t-test, p < 0.001), 그 감소 폭은 업무형 역에서 가장 크고 번화가·거점형 역에서 가장 작습니다(ANOVA, p < 0.001). 또한 행정 통계와 비교하면, 업무형 역이 속한 동은 종사자 수가 거주 인구의 약 2.9배이고 주거형 역이 속한 동은 0.27배로, 군집 이름이 실제 도시 구조와 일치합니다(Kruskal-Wallis, p < 0.001).
# 4. **역의 성격은 연속적인 스펙트럼이다.** 출근 지수와 PCA 지도는 주거지와 업무지 사이에 뚜렷한 경계가 없다는 것을 보여 줍니다. 이는 많은 지역에 주거와 업무가 어느 정도 섞여 있다는 서울의 현실을 반영합니다.
#
# ### 한계와 더 해 볼 만한 것
#
# - **교통카드 데이터의 한계**: 이 데이터는 승차와 하차 인원만 알려 줄 뿐, 한 사람이 어디서 타서 어디서 내렸는지(출발지와 목적지 쌍)는 알려 주지 않습니다. 출발지-목적지(OD) 데이터가 있다면 "신림에서 탄 사람들이 어디로 출근하는지"까지 분석할 수 있습니다.
# - **환승역 문제**: 환승 인원이 승하차 집계에 어떻게 반영되는지에 따라 대형 환승역의 패턴이 왜곡될 수 있습니다.
# - **공간 분석 보완**: 이 튜토리얼에서는 역을 행정동 단위로 행정 통계와 연결했고, 서울 밖 역은 비교에서 빠졌습니다. 역 반경 500m 단위로 사업체와 인구를 집계하고 경기도 통계까지 합치면 더 정확하고 넓은 검증이 가능합니다. 또 [folium](https://python-visualization.github.io/folium/) 같은 라이브러리로 지도 위에 군집을 표시하면, 업무형 역이 어떤 축을 따라 모여 있는지 한눈에 볼 수 있을 것입니다.
# - **시간에 따른 변화**: 시간대별 데이터는 2015년부터 있으므로, 같은 분석을 연도별로 반복하면 코로나19 이후 재택근무가 출근 패턴을 어떻게 바꿨는지, 새 업무지구(예: 성수, 마곡)가 언제부터 업무형으로 바뀌었는지 추적할 수 있습니다.
#
# ### 더 공부하고 싶다면
#
# - [Python for Data Analysis (Wes McKinney)](https://wesmckinney.com/book/): pandas를 만든 사람이 쓴 책으로, 이 튜토리얼의 데이터 정리 기법이 자세히 나와 있습니다. 온라인에서 무료로 읽을 수 있습니다.
# - [An Introduction to Statistical Learning (ISLR)](https://www.statlearning.com/): k-means, PCA, decision tree, cross-validation을 수식과 직관 모두로 설명하는 대표적인 교재입니다. 무료 PDF가 공개되어 있습니다.
# - [StatQuest: K-means clustering](https://www.youtube.com/watch?v=4b5d3muPQmA)와 [StatQuest: PCA](https://www.youtube.com/watch?v=FgakZw6K1QQ): 그림으로 알고리즘을 직관적으로 설명하는 영상입니다.
# - [서울 열린데이터광장](https://data.seoul.go.kr): 버스 승하차, 따릉이 대여, 생활인구 등 이 분석을 확장할 수 있는 다양한 서울시 데이터가 있습니다.
