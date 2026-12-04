from operator import ge
import sqlite3 
import pandas as pd 
import streamlit as st 
import json 
import os 

st.set_page_config(page_title="AI KelolaLimbah - Evaluation Dashboard", layout="wide")

_BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DB_PATH = os.path.join(_BASE_DIR, "data", "trulens_eval.sqlite")

def get_db_connection() : 
    return sqlite3.connect(DB_PATH) 

st.title("KelolaLimbah Evaluation Dashboard")
st.markdown("This dashboard provides insights into the evaluation results of the AI KelolaLimbah system.")

if not os.path.exists(DB_PATH) : 
    st.error(f"Database tidak ditemukan di {DB_PATH}")

query_records = "SELECT record_id, input, output, ts, tags FROM trulens_records ORDER BY ts DESC LIMIT 100"
query_feedbacks = "SELECT record_id, name, result, status FROM trulens_feedbacks"

try : 
    with get_db_connection() as conn : 
        df_records = pd.read_sql_query(query_records, conn)
        df_feedbacks = pd.read_sql_query(query_records,conn)
except Exception as e : 
    st.error(f"Gagal Membaca Database: {e}")
    st.stop()
if df_records.empty : 
    st.info("Belum ada data evaluasi. Silakan ajukan pertanyaan di chatbot terlebih dahulu.")
    st.stop()

df_records["input_text"] = df_records["input"].apply(lambda x : json.loads(x)[0] if pd.notnull(x) and x.startswith('[') else x)
df_records["output_text"] = df_records["output"].apply(lambda x : json.loads(x)[0] if pd.notnull(x) and x.startswith('[') else x)
df_records['timestamp'] = pd.to_datetime(df_records['ts'], unit='s')

df_feedbacks = df_feedbacks.dropna(subset=['result'])
df_pivot = df_feedbacks.pivot_table(index='record_id', columns='name', values='result').reset_index()

df_merged = pd.merge(df_records, df_pivot, on="record_id", how="left")

display_cols = ['timestamp', 'input_text', 'output_text']
metrics = [col for col in df_pivot.columns if col != 'record_id']
display_cols.extend(metrics)

st.subheader("Summary Metrics")
cols = st.columns(len(metrics) if metrics else 1)
for i, metric in enumerate(metrics):
    avg_val = df_merged[metric].mean()
    cols[i].metric(label=f"Average {metric}", value=f"{avg_val:.2f}" if pd.notnull(avg_val) else "N/A")

st.markdown("---")
st.subheader("Detail Evaluasi Per Pertanyaan")

for _, row in df_merged.iterrows():
    with st.expander(f"{row['timestamp'].strftime('%Y-%m-%d %H:%M:%S')} | {str(row['input_text'])[:50]}..."):
        st.markdown("**User Query:**")
        st.info(row['input_text'])
        
        st.markdown("**AI Response:**")
        st.success(row['output_text'])
        
        st.markdown("**Scores:**")
        score_cols = st.columns(len(metrics))
        for i, metric in enumerate(metrics):
            val = row.get(metric)
            score_cols[i].metric(label=metric, value=f"{val:.2f}" if pd.notnull(val) else "Processing...")

st.markdown("---")
st.markdown("Jika metrics bernilai 'Processing...', artinya Qwen masih menghitung skor di background.")
