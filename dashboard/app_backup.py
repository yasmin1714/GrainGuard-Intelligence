from pathlib import Path
import json
import pandas as pd
import plotly.express as px
import streamlit as st
from streamlit_autorefresh import st_autorefresh

# -------------------- CONFIG --------------------
ROOT = Path(__file__).resolve().parent.parent
RAW_FILE = ROOT / 'data/raw/warehouse_sensor_data.csv'
PRED_FILE = ROOT / 'data/live_inference/live_predictions.csv'
EVENT_FILE = ROOT / 'data/live_inference/anomaly_events.csv'
GRAIN_META = ROOT / 'models/environmental_risk_metadata.json'
BEEF_META = ROOT / 'models/beef_experiment/model_metadata.json'
ANOMALY_DIR = ROOT / 'models/live_anomaly'
NODES = ['NODE_01', 'NODE_02', 'NODE_03']
SENSORS = {'Temperature': ('temperature', '°C'), 'Humidity': ('humidity', '%'), 'MQ135 raw response': ('mq135_raw', 'ADC')}
TZ = 'Asia/Kolkata'
ACTIVE_SECONDS, DELAYED_SECONDS = 180, 600

st.set_page_config(page_title='IoT-Fungal | Warehouse Intelligence', page_icon='🌱', layout='wide')
st_autorefresh(interval=5000, key='iot_fungal_refresh')

# -------------------- THEME --------------------
st.markdown('''<style>
.stApp{background:radial-gradient(circle at 85% 0%,rgba(43,91,128,.18),transparent 28%),linear-gradient(145deg,#08111f,#0b1728);color:#edf4fc}
[data-testid="stHeader"]{background:rgba(8,17,31,.88)}
[data-testid="stSidebar"]{background:#0c1727;border-right:1px solid #263a52}
[data-testid="stSidebar"] *{color:#dce8f6}
h1,h2,h3,h4,p,label{color:inherit}
.hero{padding:22px 26px;border:1px solid #29425d;border-radius:20px;background:linear-gradient(115deg,#172a41,#0d1d2f);margin-bottom:18px;box-shadow:0 14px 40px #0003}
.eyebrow{color:#78dcb6;font-size:11px;font-weight:800;letter-spacing:1.6px}
.hero-title{font-size:30px;font-weight:850;color:#f5f9ff;letter-spacing:-.7px}
.hero-sub,.muted{color:#a9bdd4;font-size:14px}
.section-kicker{color:#9fb4cc;font-size:11px;font-weight:800;letter-spacing:1.4px;text-transform:uppercase;margin:4px 0 10px}
.node-card,.model-box{background:linear-gradient(145deg,#17283e,#101d30);border:1px solid #2a405b;border-radius:17px;padding:17px 18px;box-shadow:0 9px 24px #0002}
.node-card{min-height:190px}.node-top{display:flex;align-items:center;justify-content:space-between;gap:8px}
.node-title,.model-title{font-size:15px;font-weight:800;color:#eef5fc}.node-reading{font-size:29px;font-weight:850;color:white;margin-top:15px}
.node-detail,.model-copy{color:#b3c3d6;font-size:13px;margin-top:5px;line-height:1.55}
.status-pill{display:inline-flex;align-items:center;gap:7px;border-radius:999px;padding:5px 10px;font-size:11px;font-weight:800;border:1px solid transparent}
.pill-live{color:#70e2b6;background:#35d49a18;border-color:#35d49a44}.pill-warn{color:#ffd28a;background:#f6bd6018;border-color:#f6bd6044}.pill-off{color:#ff9aaa;background:#ff657a18;border-color:#ff657a44}
.pulse{width:8px;height:8px;border-radius:50%;display:inline-block;background:#35d49a;box-shadow:0 0 0 0 #35d49a88;animation:pulse 1.8s infinite}
.pulse-warn{background:#f6bd60;box-shadow:0 0 0 0 #f6bd6088}.pulse-off{background:#ff657a;box-shadow:none;animation:none}
@keyframes pulse{0%{box-shadow:0 0 0 0 #35d49a88}70%{box-shadow:0 0 0 8px #35d49a00}100%{box-shadow:0 0 0 0 #35d49a00}}
.model-box{min-height:190px}.model-title{font-size:16px;margin-bottom:9px}.model-foot{color:#f6c978;font-size:12px;margin-top:12px}
.alert-card{border:1px solid #ff657a66;background:linear-gradient(100deg,#701f343f,#1a1d2f);border-radius:13px;padding:13px 16px;margin:8px 0}
.success-card{border:1px solid #35d49a44;background:#17584529;border-radius:13px;padding:13px 16px}
div[data-testid="stMetric"]{background:linear-gradient(145deg,#17283e,#101d30);border:1px solid #2a405b;border-radius:15px;padding:14px 16px}
[data-testid="stMetricLabel"]{color:#a9bbd0!important}[data-testid="stMetricValue"]{color:#f5f9ff!important}
.stCaption,small{color:#9fb2c9!important}.stTabs [data-baseweb="tab"]{color:#c6d5e6}
.stDownloadButton button{border:1px solid #3b6286;background:#17314d;color:#eaf4ff;border-radius:10px;font-weight:700}
hr{border-color:#263a52!important}
</style>''', unsafe_allow_html=True)

# -------------------- DATA HELPERS --------------------
def load_csv(path):
    try:
        return pd.read_csv(path) if path.exists() and path.stat().st_size else pd.DataFrame()
    except Exception as exc:
        st.warning(f'Could not read {path.name}: {exc}')
        return pd.DataFrame()

def load_json(path):
    try:
        return json.loads(path.read_text(encoding='utf-8')) if path.exists() else {}
    except Exception:
        return {}

def prepare(df):
    df = df.copy()
    if df.empty: return df
    if 'timestamp' in df:
        df['timestamp'] = pd.to_datetime(df['timestamp'], utc=True, errors='coerce').dt.tz_convert(TZ)
    for c in ['temperature','humidity','mq135_raw','mq135_voltage','anomaly_score']:
        if c in df: df[c] = pd.to_numeric(df[c], errors='coerce')
    if 'node_id' in df: df['node_id'] = df['node_id'].astype(str)
    return df

def latest_by_node(df):
    if df.empty or 'node_id' not in df: return pd.DataFrame()
    if 'timestamp' in df: df = df.sort_values('timestamp')
    return df.groupby('node_id', as_index=False).tail(1)

def health(ts, now):
    if pd.isna(ts): return 'NO DATA','off'
    age = max(0,(now-ts).total_seconds())
    if age <= ACTIVE_SECONDS: return 'LIVE','live'
    if age <= DELAYED_SECONDS: return 'DELAYED','warn'
    return 'OFFLINE','off'

def csv_bytes(df):
    out=df.copy()
    if 'timestamp' in out: out['timestamp']=out['timestamp'].astype(str)
    return out.to_csv(index=False).encode('utf-8-sig')

def plot_style(fig,height=360):
    fig.update_layout(template='plotly_dark',paper_bgcolor='rgba(0,0,0,0)',plot_bgcolor='rgba(12,23,39,.45)',height=height,margin=dict(l=12,r=12,t=55,b=12),font=dict(color='#dce8f6'),hovermode='x unified')
    fig.update_xaxes(showgrid=True,gridcolor='rgba(130,160,190,.12)')
    fig.update_yaxes(showgrid=True,gridcolor='rgba(130,160,190,.12)')
    return fig

def section(name,desc=None):
    st.markdown(f'<div class="section-kicker">{name}</div>',unsafe_allow_html=True)
    if desc: st.caption(desc)

raw=prepare(load_csv(RAW_FILE)); predictions=prepare(load_csv(PRED_FILE)); events=prepare(load_csv(EVENT_FILE))
grain_meta=load_json(GRAIN_META); beef_meta=load_json(BEEF_META)
now=pd.Timestamp.now(tz=TZ); latest_raw=latest_by_node(raw); latest_pred=latest_by_node(predictions)
if not events.empty and 'classification' in events: events=events[events['classification'].astype(str).str.upper().eq('ANOMALY')].copy()

# Alert toast is emitted once per new node/timestamp key per browser session.
if 'seen_alerts' not in st.session_state: st.session_state.seen_alerts=set()
if not events.empty and {'timestamp','node_id'}.issubset(events.columns):
    for _,a in events.sort_values('timestamp',ascending=False).head(50).iterrows():
        key=f"{a['node_id']}|{a['timestamp']}"
        if key not in st.session_state.seen_alerts:
            st.toast(f"Anomaly detected at {a['node_id']}",icon='🚨')
            st.session_state.seen_alerts.add(key)

# -------------------- SIDEBAR / HEADER --------------------
st.sidebar.markdown('## 🌱 IoT-Fungal')
st.sidebar.caption('WAREHOUSE INTELLIGENCE PLATFORM')
st.sidebar.divider()
page=st.sidebar.radio('WORKSPACE',['Overview','Live Sensors','Anomaly Center','Model Performance','Data & Reports'])
st.sidebar.divider(); st.sidebar.markdown('**SYSTEM PIPELINE**')
st.sidebar.caption('ESP32 → Blynk → Python → CSV → Isolation Forest')
st.sidebar.success('Auto-refresh enabled · 5 seconds')
st.sidebar.caption(f"Dashboard time: {now.strftime('%d %b %Y · %I:%M:%S %p IST')}")
if st.sidebar.button('Refresh dashboard now',use_container_width=True): st.rerun()

st.markdown('''<div class="hero"><div class="eyebrow">SMART STORAGE · EDGE IOT · ENVIRONMENTAL INTELLIGENCE</div><div class="hero-title">🌱 IoT-Fungal Intelligence</div><div class="hero-sub">Multi-node warehouse monitoring, live sensor telemetry and environmental anomaly surveillance.</div></div>''',unsafe_allow_html=True)
latest_time=raw['timestamp'].max() if not raw.empty and 'timestamp' in raw else pd.NaT
if pd.notna(latest_time):
    age=max(0,(now-latest_time).total_seconds())
    if age<=ACTIVE_SECONDS: st.caption(f"Latest sensor update: {latest_time.strftime('%d %b %Y, %I:%M:%S %p IST')} · {int(age)} seconds ago")
    else: st.warning(f"Latest sensor update was {int(age//60)} minutes ago. Check the Blynk receiver and ESP32 connection if unexpected.")
else: st.warning('No sensor records found. Waiting for the ESP32 → Blynk → CSV pipeline.')

# -------------------- OVERVIEW --------------------
if page=='Overview':
    section('WAREHOUSE OVERVIEW','Live operational snapshot from the three deployed sensor nodes.')
    labels=predictions['classification'].astype(str).str.upper() if not predictions.empty and 'classification' in predictions else pd.Series(dtype=str)
    anomalies=int(labels.eq('ANOMALY').sum()); normals=int(labels.eq('NORMAL').sum())
    states={}
    for node in NODES:
        r=latest_raw[latest_raw.node_id==node] if not latest_raw.empty else pd.DataFrame()
        states[node]=health(r.iloc[0].get('timestamp',pd.NaT),now)[0] if not r.empty else 'NO DATA'
    live=sum(v=='LIVE' for v in states.values()); delayed=sum(v=='DELAYED' for v in states.values()); offline=3-live-delayed
    k=st.columns(4); k[0].metric('Sensor records',f'{len(raw):,}'); k[1].metric('Live nodes',f'{live}/3',f'{delayed} delayed · {offline} offline'); k[2].metric('Unique predictions',f'{len(predictions):,}',f'{normals} normal'); k[3].metric('Anomaly alerts',anomalies,'Requires review' if anomalies else 'No anomaly events')
    st.divider(); section('LIVE NODE STATUS','Connectivity is estimated from the age of each node’s latest CSV reading.')
    cols=st.columns(3)
    for i,node in enumerate(NODES):
        with cols[i]:
            r=latest_raw[latest_raw.node_id==node] if not latest_raw.empty else pd.DataFrame(); p=latest_pred[latest_pred.node_id==node] if not latest_pred.empty else pd.DataFrame()
            if r.empty: h,hkey='NO DATA','off'; temp=hum=mq=None; seen='No readings received'
            else:
                row=r.iloc[0]; h,hkey=health(row.get('timestamp',pd.NaT),now); temp=row.get('temperature'); hum=row.get('humidity'); mq=row.get('mq135_raw'); seen=row['timestamp'].strftime('%I:%M:%S %p IST') if pd.notna(row.get('timestamp')) else 'Unknown'
            cls=str(p.iloc[0].get('classification','BASELINE / NO PREDICTION')).upper() if not p.empty else 'BASELINE / NO PREDICTION'
            healthpill={'live':'pill-live','warn':'pill-warn','off':'pill-off'}[hkey]; healthpulse={'live':'pulse','warn':'pulse-warn','off':'pulse-off'}[hkey]
            cpill='pill-off' if cls=='ANOMALY' else ('pill-live' if cls=='NORMAL' else 'pill-warn'); cpulse='pulse-off' if cls=='ANOMALY' else ('pulse' if cls=='NORMAL' else 'pulse-warn')
            st.markdown(f'''<div class="node-card"><div class="node-top"><div class="node-title">{node}</div><span class="status-pill {healthpill}"><span class="pulse {healthpulse}"></span>{h}</span></div><div class="node-reading">{f'{temp:.1f} °C' if pd.notna(temp) else '— °C'}</div><div class="node-detail">Humidity&nbsp; <b>{f'{hum:.1f}%' if pd.notna(hum) else '—'}</b></div><div class="node-detail">MQ135 raw&nbsp; <b>{f'{mq:.0f}' if pd.notna(mq) else '—'}</b></div><div style="margin-top:13px"><span class="status-pill {cpill}"><span class="pulse {cpulse}"></span>{cls}</span></div><div class="node-detail" style="font-size:11px;margin-top:10px">Last reading · {seen}</div></div>''',unsafe_allow_html=True)
    st.divider(); section('ENVIRONMENTAL TELEMETRY','Compare sensor trends across nodes over time.')
    if raw.empty or 'timestamp' not in raw: st.info('Sensor history will appear when readings arrive.')
    else:
        a,b=st.columns([1,2])
        with a:
            metric_label=st.selectbox('Sensor channel',list(SENSORS)); selected_nodes=st.multiselect('Nodes',NODES,default=NODES); hours=st.selectbox('Time window',[1,3,6,12,24,72,168],index=4,format_func=lambda x:f'Last {x} hours')
        metric,unit=SENSORS[metric_label]; chart=raw[raw.node_id.isin(selected_nodes)&raw.timestamp.ge(now-pd.Timedelta(hours=hours))].dropna(subset=['timestamp',metric])
        if chart.empty: st.info('No readings in the selected time window.')
        else:
            fig=px.line(chart.sort_values('timestamp'),x='timestamp',y=metric,color='node_id',markers=True,title=f'{metric_label} · {unit}'); fig.update_traces(line=dict(width=2.5),marker=dict(size=5)); fig.update_yaxes(title=unit); st.plotly_chart(plot_style(fig,390),use_container_width=True)
    st.divider(); section('ALERT SNAPSHOT')
    if events.empty: st.markdown('<div class="success-card">✓ No anomaly events recorded. This is not proof of fungal absence.</div>',unsafe_allow_html=True)
    else:
        st.markdown(f'<div class="alert-card">🚨 <b>{len(events)} anomaly event(s)</b> recorded. Review the Anomaly Center.</div>',unsafe_allow_html=True); st.dataframe(events.sort_values('timestamp',ascending=False).head(5),use_container_width=True,hide_index=True)

# -------------------- LIVE SENSORS --------------------
elif page=='Live Sensors':
    section('LIVE SENSOR EXPLORER','Inspect node-level readings and compare environmental changes.')
    if raw.empty: st.info('No sensor data is available.')
    else:
        a,b,c=st.columns(3)
        with a: nodes=st.multiselect('Select nodes',NODES,default=NODES)
        with b: metric_label=st.selectbox('Sensor channel',list(SENSORS))
        with c: hours=st.selectbox('History window',[1,3,6,12,24,72,168],index=4,format_func=lambda x:f'{x} hours')
        metric,unit=SENSORS[metric_label]; view=raw[raw.node_id.isin(nodes)&raw.timestamp.ge(now-pd.Timedelta(hours=hours))].dropna(subset=['timestamp',metric]).sort_values('timestamp')
        if view.empty: st.info('No readings match the selected filters.')
        else:
            fig=px.line(view,x='timestamp',y=metric,color='node_id',markers=True,title=f'{metric_label} history'); fig.update_traces(line=dict(width=2.5)); fig.update_yaxes(title=unit); st.plotly_chart(plot_style(fig,430),use_container_width=True)
            latest=latest_by_node(view)
            bar=px.bar(latest,x='node_id',y=metric,color='node_id',text_auto='.2f',title=f'Latest {metric_label} by node'); st.plotly_chart(plot_style(bar,300),use_container_width=True)
        st.subheader('Latest sensor readings'); st.dataframe(raw[raw.node_id.isin(nodes)].sort_values('timestamp',ascending=False).head(30),use_container_width=True,hide_index=True)
        st.download_button('⬇ Export selected sensor history',csv_bytes(view),'iot_fungal_sensor_history.csv','text/csv')

# -------------------- ANOMALY CENTER --------------------
elif page=='Anomaly Center':
    section('ANOMALY CENTER','Live classifications generated by the node-wise Isolation Forest models.')
    if predictions.empty: st.info('Waiting for predictions from inference/live_engine.py.')
    else:
        labels=predictions.classification.astype(str).str.upper() if 'classification' in predictions else pd.Series(dtype=str); normal=predictions[labels.eq('NORMAL')]; anomaly=predictions[labels.eq('ANOMALY')]
        a,b,c=st.columns(3); a.metric('Total predictions',len(predictions)); b.metric('Normal',len(normal)); c.metric('Anomalies',len(anomaly))
        left,right=st.columns(2)
        with left:
            dist=predictions.classification.astype(str).str.upper().value_counts().rename_axis('Classification').reset_index(name='Count')
            if not dist.empty:
                fig=px.pie(dist,names='Classification',values='Count',hole=.62,title='Prediction distribution',color='Classification',color_discrete_map={'NORMAL':'#35d49a','ANOMALY':'#ff657a'}); st.plotly_chart(plot_style(fig,320),use_container_width=True)
        with right:
            counts=predictions.assign(classification=predictions.classification.astype(str).str.upper()).groupby(['node_id','classification']).size().reset_index(name='Count')
            fig=px.bar(counts,x='node_id',y='Count',color='classification',barmode='group',title='Classifications by node',color_discrete_map={'NORMAL':'#35d49a','ANOMALY':'#ff657a'}); st.plotly_chart(plot_style(fig,320),use_container_width=True)
        st.subheader('🚨 Anomaly event feed')
        if anomaly.empty: st.markdown('<div class="success-card">✓ No anomalies detected in saved prediction history. This is not proof of fungal absence.</div>',unsafe_allow_html=True)
        else:
            for _,r in anomaly.sort_values('timestamp',ascending=False).head(15).iterrows():
                t=r.timestamp.strftime('%d %b %Y · %I:%M:%S %p IST') if pd.notna(r.timestamp) else 'Time unavailable'; score=r.get('anomaly_score'); scoretxt=f'{score:.5f}' if pd.notna(score) else 'Not available'
                st.markdown(f'''<div class="alert-card">🚨 <b>{r.get('node_id','Unknown')} · ANOMALY</b><div class="model-copy">{t}</div><div class="model-copy">Temperature: {r.get('temperature')} °C · Humidity: {r.get('humidity')}% · MQ135: {r.get('mq135_raw')}</div><div class="model-copy">Isolation Forest decision score: {scoretxt}</div></div>''',unsafe_allow_html=True)
        chosen=st.multiselect('Filter prediction nodes',NODES,default=NODES); filtered=predictions[predictions.node_id.isin(chosen)].sort_values('timestamp',ascending=False); st.dataframe(filtered,use_container_width=True,hide_index=True)
        st.download_button('⬇ Export prediction history',csv_bytes(filtered),'iot_fungal_predictions.csv','text/csv')

# -------------------- MODEL PERFORMANCE --------------------
elif page=='Model Performance':
    section('MODEL PERFORMANCE & REGISTRY','Model availability, training-domain information and observed live inference activity.')
    grain_ok=(ROOT/'models/environmental_risk_xgboost.pkl').exists() and (ROOT/'models/risk_label_encoder.pkl').exists(); beef_ok=(ROOT/'models/beef_experiment/best_beef_freshness_model.pkl').exists(); saved={n:(ANOMALY_DIR/f'{n.lower()}_isolation_forest.pkl').exists() for n in NODES}
    a,b,c=st.columns(3); a.metric('Grain model files','Available' if grain_ok else 'Check files'); b.metric('Beef model file','Available' if beef_ok else 'Not found'); c.metric('Live node models',f'{sum(saved.values())}/3')
    cols=st.columns(3)
    with cols[0]:
        st.markdown(f'''<div class="model-box"><div class="model-title">🌾 Grain environmental risk</div><div class="model-copy"><b>Algorithm:</b> XGBoost<br><b>Training records:</b> {grain_meta.get('training_records','—')}<br><b>Scenarios:</b> {grain_meta.get('scenario_count','—')}<br><b>Classes:</b> {', '.join(grain_meta.get('classes',[]))}<br><b>Features:</b> {len(grain_meta.get('features',[]))}</div><div class="model-foot">Synthetic grain simulation · Not validated on live warehouse data</div></div>''',unsafe_allow_html=True)
    with cols[1]:
        score=beef_meta.get('best_macro_f1'); scoretxt=f'{score:.4f}' if isinstance(score,(int,float)) else 'Not provided'
        st.markdown(f'''<div class="model-box"><div class="model-title">🥩 Beef e-nose freshness</div><div class="model-copy"><b>Algorithm:</b> {beef_meta.get('best_model','XGBoost')}<br><b>Training records:</b> {beef_meta.get('training_records','—')}<br><b>Testing records:</b> {beef_meta.get('testing_records','—')}<br><b>Classes:</b> {', '.join(map(str,beef_meta.get('classes',[])))}<br><b>Best macro F1:</b> {scoretxt}</div><div class="model-foot">Public beef dataset · Not a grain classifier</div></div>''',unsafe_allow_html=True)
    with cols[2]:
        nnormal=int(predictions.classification.astype(str).str.upper().eq('NORMAL').sum()) if not predictions.empty and 'classification' in predictions else 0
        st.markdown(f'''<div class="model-box"><div class="model-title">📡 Live anomaly detection</div><div class="model-copy"><b>Algorithm:</b> Isolation Forest<br><b>Node models saved:</b> {sum(saved.values())}/3<br><b>Predictions:</b> {len(predictions)}<br><b>Normal:</b> {nnormal}<br><b>Anomalies:</b> {len(events)}</div><div class="model-foot">Node-wise baseline models using real sensor readings</div></div>''',unsafe_allow_html=True)
    st.divider(); st.subheader('Live node model registry'); rows=[]
    for node in NODES:
        mp=ANOMALY_DIR/f'{node.lower()}_metadata.json'; meta=load_json(mp)
        rows.append({'Node':node,'Model file':'Available' if saved[node] else 'Missing','Baseline records':meta.get('baseline_count','—'),'Features':', '.join(meta.get('features',[])),'Varying features':', '.join(meta.get('varying_features',[]))})
    st.dataframe(pd.DataFrame(rows),use_container_width=True,hide_index=True)
    with st.expander('Grain model metadata'): st.json(grain_meta or {'status':'Metadata unavailable'})
    with st.expander('Beef model metadata'): st.json(beef_meta or {'status':'Metadata unavailable'})
    st.info('The beef macro-F1 belongs to its beef e-nose evaluation dataset, not fungal detection. The live Isolation Forest has no ground-truth labels here, so accuracy, precision and recall are not calculated.')

# -------------------- DATA & REPORTS --------------------
elif page=='Data & Reports':
    section('DATA EXPORT & MONITORING REPORTS','Download raw readings, inference history, anomaly events and a point-in-time summary.')
    t1,t2,t3,t4=st.tabs(['Sensor CSV','Prediction CSV','Anomaly CSV','Monitoring report'])
    with t1:
        st.metric('Raw sensor records',len(raw)); st.dataframe(raw.sort_values('timestamp',ascending=False).head(100) if not raw.empty else raw,use_container_width=True,hide_index=True); st.download_button('⬇ Download all sensor records',csv_bytes(raw),'warehouse_sensor_data_export.csv','text/csv')
    with t2:
        st.metric('Prediction records',len(predictions)); st.dataframe(predictions.sort_values('timestamp',ascending=False).head(100) if not predictions.empty else predictions,use_container_width=True,hide_index=True); st.download_button('⬇ Download all predictions',csv_bytes(predictions),'warehouse_live_predictions.csv','text/csv')
    with t3:
        st.metric('Anomaly events',len(events)); st.dataframe(events.sort_values('timestamp',ascending=False) if not events.empty else events,use_container_width=True,hide_index=True); st.download_button('⬇ Download anomaly events',csv_bytes(events),'warehouse_anomaly_events.csv','text/csv')
    with t4:
        labels=predictions.classification.astype(str).str.upper() if not predictions.empty and 'classification' in predictions else pd.Series(dtype=str)
        lines=['IOT-FUNGAL WAREHOUSE MONITORING REPORT','='*48,f'Generated: {now.strftime("%d %B %Y, %I:%M:%S %p IST")}','',f'Raw sensor records: {len(raw)}',f'Prediction records: {len(predictions)}',f'Anomaly events: {len(events)}',f'Normal predictions: {int(labels.eq("NORMAL").sum())}',f'Anomaly predictions: {int(labels.eq("ANOMALY").sum())}','','NODE SUMMARY']
        for node in NODES:
            nr=raw[raw.node_id==node] if not raw.empty and 'node_id' in raw else pd.DataFrame(); npred=predictions[predictions.node_id==node] if not predictions.empty and 'node_id' in predictions else pd.DataFrame(); lr=latest_raw[latest_raw.node_id==node] if not latest_raw.empty else pd.DataFrame()
            if lr.empty: status='NO DATA'; vals='No readings'
            else:
                r=lr.iloc[0]; status=health(r.get('timestamp',pd.NaT),now)[0]; vals=f"Temperature={r.get('temperature')}, Humidity={r.get('humidity')}, MQ135={r.get('mq135_raw')}"
            lines += [f'{node}:',f'  Connectivity estimate: {status}',f'  Raw records: {len(nr)}',f'  Predictions: {len(npred)}',f'  Latest readings: {vals}']
        lines += ['','MODEL NOTES','Grain XGBoost: synthetic environmental-risk model; real sensor calibration is not established.','Beef XGBoost: public beef e-nose freshness model; not a grain classifier.','Isolation Forest: node-wise environmental sensor anomaly detection.','','INTERPRETATION','Anomaly classifications identify unusual sensor patterns, not confirmed fungal growth.','No anomaly events does not prove fungal absence.']
        report='\n'.join(lines); st.text_area('Report preview',report,height=380); st.download_button('⬇ Download monitoring report',report.encode('utf-8'),'iot_fungal_monitoring_report.txt','text/plain')

st.divider(); st.caption('IoT-Fungal · ESP32 + DHT11 + MQ135 · Blynk CSV pipeline · Node-wise Isolation Forest · Auto-refresh every 5 seconds')
