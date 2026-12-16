import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from pathlib import Path
from datetime import datetime

# 頁面基本設定
st.set_page_config(page_title="伴侶契合度數據分析儀", page_icon="💘", layout="wide")

# 路徑設定
DATA_DIR = Path("data")
QUESTIONS_FILE = DATA_DIR / "questions.csv"
LOG_FILE = DATA_DIR / "match_history.csv"

# 讀取題庫
@st.cache_data
def load_questions():
    return pd.read_csv(QUESTIONS_FILE)

df_q = load_questions()

# 初始化 Session State（用來暫存雙方作答並實現防偷看隔離）
if "answers_a" not in st.session_state:
    st.session_state.answers_a = None
if "answers_b" not in st.session_state:
    st.session_state.answers_b = None
if "name_a" not in st.session_state:
    st.session_state.name_a = "伴侶 A"
if "name_b" not in st.session_state:
    st.session_state.name_b = "伴侶 B"

# 側邊欄：Demo 快速測試與重置功能
with st.sidebar:
    st.header("⚙️ 系統控制面板")
    st.caption("作答量表：1 = 非常不同意 ｜ 5 = 非常同意")
    
    if st.button("🎲 一鍵載入 Demo 測試數據", use_container_width=True):
        st.session_state.name_a = "Alex"
        st.session_state.name_b = "Jamie"
        st.session_state.answers_a = {row["id"]: int(np.random.randint(1, 6)) for _, row in df_q.iterrows()}
        st.session_state.answers_b = {row["id"]: int(np.random.randint(1, 6)) for _, row in df_q.iterrows()}
        st.success("已載入模擬作答數據，請直接查看「分析報告」分頁！")

    if st.button("🔄 清空所有作答重新開始", use_container_width=True):
        st.session_state.answers_a = None
        st.session_state.answers_b = None
        st.rerun()

st.title("💘 伴侶適合度多維度數據分析工具")
st.markdown("透過 **加權距離演算法** 與 **餘弦相似度**，將主觀的感情觀轉化為可量化的契合度指標。")

# 建立三個分頁
tab1, tab2, tab3 = st.tabs(["1️⃣ 伴侶 A 作答區", "2️⃣ 伴侶 B 作答區", "3️⃣ 契合度數據分析報告"])

# --- 分頁 1：伴侶 A ---
with tab1:
    if st.session_state.answers_a is not None:
        st.success(f"🔒 **{st.session_state.name_a}** 已完成作答並鎖定答案（防偷看保護中）。請將螢幕交給伴侶 B！")
    else:
        with st.form("form_partner_a"):
            name_a = st.text_input("請輸入你的暱稱", value="伴侶 A")
            temp_a = {}
            for _, row in df_q.iterrows():
                st.markdown(f"**Q{row['id']}. [{row['dimension']}]** {row['question']}")
                temp_a[row["id"]] = st.slider(
                    f"選擇同意程度 (Q{row['id']})", 1, 5, 3, key=f"a_{row['id']}", label_visibility="collapsed"
                )
            submitted_a = st.form_submit_button("✅ 送出並隱藏我的答案", use_container_width=True)
            if submitted_a:
                st.session_state.name_a = name_a
                st.session_state.answers_a = temp_a
                st.rerun()

# --- 分頁 2：伴侶 B ---
with tab2:
    if st.session_state.answers_b is not None:
        st.success(f"🔒 **{st.session_state.name_b}** 已完成作答！請點擊上方「3️⃣ 契合度數據分析報告」查看結果。")
    else:
        with st.form("form_partner_b"):
            name_b = st.text_input("請輸入你的暱稱", value="伴侶 B")
            temp_b = {}
            for _, row in df_q.iterrows():
                st.markdown(f"**Q{row['id']}. [{row['dimension']}]** {row['question']}")
                temp_b[row["id"]] = st.slider(
                    f"選擇同意程度 (Q{row['id']})", 1, 5, 3, key=f"b_{row['id']}", label_visibility="collapsed"
                )
            submitted_b = st.form_submit_button("✅ 送出並解鎖分析報告", use_container_width=True)
            if submitted_b:
                st.session_state.name_b = name_b
                st.session_state.answers_b = temp_b
                st.rerun()

# --- 分頁 3：分析報告 ---
with tab3:
    if st.session_state.answers_a is None or st.session_state.answers_b is None:
        st.info("⏳ 請先完成「伴侶 A」與「伴侶 B」的作答，分析報告將自動解鎖。（或點擊左側邊欄載入 Demo 數據）")
    else:
        # 整合數據進行計算
        df_res = df_q.copy()
        df_res["score_a"] = df_res["id"].map(st.session_state.answers_a)
        df_res["score_b"] = df_res["id"].map(st.session_state.answers_b)
        df_res["diff"] = (df_res["score_a"] - df_res["score_b"]).abs()
        
        # 單題契合度：差距 0 為 100%，差距 4 為 0%
        df_res["item_match_pct"] = (1 - df_res["diff"] / 4.0) * 100
        
        # 指標 1：加權總契合度
        weighted_match = np.average(df_res["item_match_pct"], weights=df_res["weight"])
        
        # 指標 2：餘弦相似度 (Cosine Similarity)
        vec_a = df_res["score_a"].to_numpy()
        vec_b = df_res["score_b"].to_numpy()
        cosine_sim = (np.dot(vec_a, vec_b) / (np.linalg.norm(vec_a) * np.linalg.norm(vec_b))) * 100

        # 指標 3：摩擦題數（差距 >= 3）
        friction_df = df_res[df_res["diff"] >= 3]

        # 頂部 KPI 卡片
        col1, col2, col3 = st.columns(3)
        col1.metric("💘 加權總契合度", f"{weighted_match:.1f}%", help="考量題目重要權重後的日常步調吻合度")
        col2.metric("🧭 價值觀向量相似度", f"{cosine_sim:.1f}%", help="基於 Cosine Similarity 計算的思維方向一致性")
        col3.metric("⚠️ 潛在摩擦預警題數", f"{len(friction_df)} 題", delta=f"共 {len(df_res)} 題", delta_color="inverse")

        st.divider()

        # 左右排版：雷達圖 vs 維度明細
        left_col, right_col = st.columns([1.2, 1])

        with left_col:
            st.subheader("📊 五大維度輪廓雷達圖")
            dim_summary = df_res.groupby("dimension", as_index=False)[["score_a", "score_b", "item_match_pct"]].mean()
            
            dims = dim_summary["dimension"].tolist()
            vals_a = dim_summary["score_a"].tolist()
            vals_b = dim_summary["score_b"].tolist()

            fig = go.Figure()
            fig.add_trace(go.Scatterpolar(
                r=vals_a + [vals_a[0]],
                theta=dims + [dims[0]],
                fill="toself",
                name=st.session_state.name_a
            ))
            fig.add_trace(go.Scatterpolar(
                r=vals_b + [vals_b[0]],
                theta=dims + [dims[0]],
                fill="toself",
                name=st.session_state.name_b
            ))
            fig.update_layout(
                polar=dict(radialaxis=dict(visible=True, range=[0, 5])),
                showlegend=True,
                height=400,
                margin=dict(t=30, b=30, l=40, r=40)
            )
            st.plotly_chart(fig, use_container_width=True)

        with right_col:
            st.subheader("🔍 維度契合度排行")
            dim_sorted = dim_summary.sort_values(by="item_match_pct", ascending=False)
            for _, r in dim_sorted.iterrows():
                st.write(f"**{r['dimension']}**：{r['item_match_pct']:.0f}%")
                st.progress(int(r["item_match_pct"]))

            best_dim = dim_sorted.iloc[0]["dimension"]
            worst_dim = dim_sorted.iloc[-1]["dimension"]
            st.success(f"✨ **最強默契領域**：你們在「**{best_dim}**」的步調最一致！")
            if len(friction_df) > 0:
                st.warning(f"💡 **建議優先溝通**：你們在「**{worst_dim}**」有較大差異，建議針對下方預警題目聊聊彼此的想法。")

        # 顯示高摩擦預警明細
        if len(friction_df) > 0:
            st.subheader("🚨 高潛在摩擦點明細（分數差距 ≥ 3 分）")
            display_friction = friction_df[["dimension", "question", "score_a", "score_b", "diff"]].rename(
                columns={
                    "dimension": "維度",
                    "question": "題目內容",
                    "score_a": st.session_state.name_a,
                    "score_b": st.session_state.name_b,
                    "diff": "分數落差"
                }
            )
            st.dataframe(display_friction, use_container_width=True, hide_index=True)

        # 將本次分析結果寫入 CSV 紀錄檔（展示數據持久化能力）
        if st.button("💾 儲存本次分析紀錄至 data/match_history.csv"):
            log_entry = pd.DataFrame([{
                "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "partner_a": st.session_state.name_a,
                "partner_b": st.session_state.name_b,
                "weighted_match_pct": round(weighted_match, 2),
                "cosine_similarity_pct": round(cosine_sim, 2),
                "friction_count": len(friction_df)
            }])
            log_entry.to_csv(LOG_FILE, mode="a", header=not LOG_FILE.exists(), index=False, encoding="utf-8-sig")
            st.toast("已成功寫入 data/match_history.csv！", icon="✅")