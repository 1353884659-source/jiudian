# -*- coding: utf-8 -*-
import warnings; warnings.filterwarnings('ignore')
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import os, io, joblib
from datetime import datetime, timedelta
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import (RandomForestClassifier, GradientBoostingClassifier,
    RandomForestRegressor, GradientBoostingRegressor)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, roc_curve, mean_absolute_error, mean_squared_error, r2_score)
try:
    from xgboost import XGBClassifier, XGBRegressor
    HAS_XGB = True
except ImportError:
    HAS_XGB = False

st.set_page_config(page_title="酒店预订需求分析与预测系统", page_icon="🏨",
    layout="wide", initial_sidebar_state="expanded")
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
PAL = ['#2E86AB','#C73E1D','#F18F01','#44BBA4','#A23B72','#393E41','#7B68EE','#E94F37','#3B1F2B','#F5A623']

st.markdown("""<style>
html,body,[class*="css"]{font-family:'Noto Serif SC',serif;background:#f7f3ed;color:#1a1a2e;}
.sys-header{background:linear-gradient(135deg,#1a1a2e 0%,#16213e 55%,#0f3460 100%);padding:2.2rem 2rem 1.8rem;border-radius:14px;margin-bottom:1.4rem;}
.sys-header h1{font-size:1.95rem;font-weight:700;color:#f0e6d3;margin:0 0 .35rem;letter-spacing:.05em;}
.sys-header p{color:#a8b4c8;margin:0;font-size:.88rem;}
.sec-title{font-size:1.15rem;font-weight:700;color:#1a1a2e;border-left:4px solid #c0392b;padding-left:.7rem;margin:1.4rem 0 .8rem;}
.alert-ok{background:#e8f5e9;border-left:4px solid #27ae60;padding:.7rem 1rem;border-radius:6px;margin:.4rem 0;font-size:.87rem;}
.alert-warn{background:#fff8e1;border-left:4px solid #F18F01;padding:.7rem 1rem;border-radius:6px;margin:.4rem 0;font-size:.87rem;}
.alert-danger{background:#fdecea;border-left:4px solid #c0392b;padding:.7rem 1rem;border-radius:6px;margin:.4rem 0;font-size:.87rem;}
.decision-box{background:white;border:1px solid #ddd5c8;border-radius:10px;padding:1.1rem 1.3rem;margin:.4rem 0;box-shadow:0 2px 8px rgba(0,0,0,.05);}
[data-testid="stSidebar"]{background:#1a1a2e !important;}
[data-testid="stSidebar"] *{color:#d4c9b8 !important;}
</style>""", unsafe_allow_html=True)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

@st.cache_data(show_spinner=False)
def load_raw():
    p1 = os.path.join(BASE_DIR, '呼和浩特酒店预订数据集_清洗后.xlsx')
    p2 = os.path.join(BASE_DIR, '呼和浩特酒店预订数据集_5000条 (1).xls')
    try: df = pd.read_excel(p1, engine='openpyxl')
    except:
        try: df = pd.read_excel(p2, engine='xlrd')
        except: df = pd.read_excel(p2, engine='openpyxl')
    for c in ['入住日期','退房日期']:
        if c in df.columns: df[c] = pd.to_datetime(df[c], errors='coerce')
    if '入住日期' in df.columns:
        df['入住月份'] = df['入住日期'].dt.month
        df['入住周几'] = df['入住日期'].dt.weekday
        df['是否周末']  = df['入住周几'].isin([5,6]).astype(int)
        df['季度_num'] = df['入住日期'].dt.quarter
    if '日均房价' in df.columns:
        df['价格分档'] = pd.cut(df['日均房价'], bins=[0,200,400,700,np.inf],
            labels=['经济(<200)','舒适(200-400)','豪华(400-700)','超豪华(>700)'])
    if '总消费' in df.columns and '客人数' in df.columns:
        df['人均消费'] = df['总消费'] / df['客人数'].replace(0,1)
    return df

@st.cache_data(show_spinner=False)
def build_daily(_df):
    df = _df.copy()
    agg = {'预订编号':'count'}
    for c in ['日均房价','提前预订天数','入住晚数','客人数',
              '是否节假日','是否草原旺季','是否旅游高峰','是否取消']:
        if c in df.columns: agg[c] = 'mean'
    d = (df.groupby('入住日期').agg(agg)
           .rename(columns={'预订编号':'日预订量'})
           .reset_index().sort_values('入住日期').reset_index(drop=True))
    for w in [7,14,30]:
        d[f'过去{w}天均值'] = d['日预订量'].rolling(w, min_periods=1).mean().shift(1)
    d['月']     = d['入住日期'].dt.month
    d['周几']   = d['入住日期'].dt.weekday
    d['是否周末'] = d['周几'].isin([5,6]).astype(int)
    d['季度']   = d['入住日期'].dt.quarter
    return d.bfill()

@st.cache_data(show_spinner=False)
def c_desc(_df): return _df.describe().T.round(3)

@st.cache_data(show_spinner=False)
def c_miss(_df):
    miss = _df.isnull().sum()
    mdf = pd.DataFrame({"缺失数量":miss,"缺失率(%)":(miss/len(_df)*100).round(2)})
    return mdf[mdf["缺失数量"]>0]

@st.cache_data(show_spinner=False)
def c_corr(_df):
    hc = [c for c in ["日均房价","总消费","提前预订天数","入住晚数",
                       "客人数","床位数","是否取消","是否节假日","是否周末"] if c in _df.columns]
    return (_df[hc].corr(), hc) if len(hc) >= 3 else (None, hc)

@st.cache_data(show_spinner=False)
def c_scatter(_df, n=1000):
    size = min(n, len(_df))
    return _df.sample(n=size, random_state=42).copy() if len(_df) > size else _df.copy()

@st.cache_data(show_spinner=False)
def c_monthly(_df):
    if '入住月份' not in _df.columns: return None
    return _df.groupby('入住月份').agg(
        预订量=('预订编号','count'), 取消率=('是否取消','mean')).reset_index()

@st.cache_data(show_spinner=False)
def c_weekly(_df):
    if '入住周几' not in _df.columns: return None
    return _df.groupby('入住周几')['预订编号'].count()

@st.cache_data(show_spinner=False)
def c_season(_df):
    if '季节' not in _df.columns: return None
    return _df.groupby('季节').agg(预订量=('预订编号','count')).reset_index()

@st.cache_data(show_spinner=False)
def c_holiday(_df):
    if '是否节假日' not in _df.columns: return None
    return _df.groupby('是否节假日').agg(
        预订量=('预订编号','count'), 均价=('日均房价','mean')).reset_index()

@st.cache_data(show_spinner=False)
def c_cust_channel(_df):
    cdata = (_df.groupby('客户类型').agg(预订量=('预订编号','count')).reset_index()
             if '客户类型' in _df.columns else None)
    chdata = (_df.groupby('预订渠道')['预订编号'].count().sort_values(ascending=False).head(8)
              if '预订渠道' in _df.columns else None)
    return cdata, chdata

@st.cache_data(show_spinner=False)
def c_cust_season_pivot(_df):
    if '客户类型' not in _df.columns or '季节' not in _df.columns: return None
    return _df.pivot_table(values='预订编号', index='客户类型',
                           columns='季节', aggfunc='count', fill_value=0)

@st.cache_data(show_spinner=False)
def c_hotel_room(_df):
    htd   = (_df.groupby('酒店类型').agg(预订量=('预订编号','count'),均价=('日均房价','mean')).reset_index()
             if '酒店类型' in _df.columns else None)
    rtd   = (_df.groupby('房型')['预订编号'].count().sort_values(ascending=False).head(8)
             if '房型' in _df.columns else None)
    pdata = (_df['价格分档'].value_counts().sort_index() if '价格分档' in _df.columns else None)
    return htd, rtd, pdata

@st.cache_data(show_spinner=False)
def c_env(_df):
    pkd = (_df.groupby('是否草原旺季').agg(预订量=('预订编号','count'),均价=('日均房价','mean')).reset_index()
           if '是否草原旺季' in _df.columns else None)
    tpd = (_df.groupby('是否旅游高峰').agg(预订量=('预订编号','count'),均价=('日均房价','mean')).reset_index()
           if '是否旅游高峰' in _df.columns else None)
    return pkd, tpd

@st.cache_data(show_spinner=False)
def c_monthly_trend(_df):
    if '入住月份' not in _df.columns: return None, 0
    m = _df.groupby(['入住月份'])['预订编号'].count().reset_index()
    m.columns = ['月份','实际预订量']
    avg = m['实际预订量'].mean()
    m['趋势线'] = np.poly1d(np.polyfit(m['月份'], m['实际预订量'], 2))(m['月份'])
    return m, avg

@st.cache_data(show_spinner=False)
def c_decision_pivot(_df):
    if '酒店类型' not in _df.columns or '客户类型' not in _df.columns: return None
    return _df.pivot_table(values='预订编号', index='客户类型',
                           columns='酒店类型', aggfunc='count', fill_value=0)

@st.cache_data(show_spinner=False)
def load_reg_model_cached():
    mp = os.path.join(BASE_DIR, 'best_reg_model.pkl')
    fp = os.path.join(BASE_DIR, 'reg_features.pkl')
    if os.path.exists(mp) and os.path.exists(fp):
        return joblib.load(mp), joblib.load(fp)
    return None, None

@st.cache_data(show_spinner=False)
def c_7day_preds(_daily):
    model_r, feat_r = load_reg_model_cached()
    if model_r is None: return None
    last_date = _daily['入住日期'].max()
    preds = []
    for i in range(1, 8):
        d = last_date + timedelta(days=i)
        row = {c: _daily[c].mean() if c in _daily.columns else 0 for c in feat_r}
        row['月'] = d.month; row['周几'] = d.weekday()
        row['是否周末'] = 1 if d.weekday() >= 5 else 0
        row['季度'] = (d.month-1)//3+1
        for w in [7,14,30]:
            k = f'过去{w}天均值'
            if k in _daily.columns: row[k] = _daily['日预订量'].tail(w).mean()
        try:    v = model_r.predict(pd.DataFrame([row]))[0]
        except: v = _daily['日预订量'].mean()
        preds.append({'日期': d.strftime('%Y-%m-%d'), '预测预订量': round(float(v), 1)})
    return pd.DataFrame(preds)

def section(title):
    st.markdown(f'<div class="sec-title">{title}</div>', unsafe_allow_html=True)

def alert(msg, kind='ok'):
    st.markdown(f'<div class="alert-{kind}">{msg}</div>', unsafe_allow_html=True)

def render_liquid_gauges(metrics: dict):
    color_list = [
        ('rgba(52,152,219,0.9)',  'rgba(41,128,185,0.6)',  '#1a6fa8'),
        ('rgba(46,204,113,0.9)',  'rgba(39,174,96,0.6)',   '#1a8a4a'),
        ('rgba(243,156,18,0.9)', 'rgba(230,126,34,0.6)',  '#b8730a'),
        ('rgba(155,89,182,0.9)', 'rgba(142,68,173,0.6)',  '#6c3483'),
    ]
    keyframes = ''
    cards = []
    for idx, (name, val) in enumerate(list(metrics.items())[:4]):
        v = float(np.clip(val, 0, 1))
        pct = v * 100
        c1, c2, ct = color_list[idx % len(color_list)]
        water_top = (1 - v) * 100
        speed1 = round(2.2 + idx * 0.3, 1)
        speed2 = round(3.0 + idx * 0.4, 1)
        keyframes += (
            f'@keyframes waveA{idx}{{0%{{transform:translateX(0)}}100%{{transform:translateX(-50%)}}}}'
            f'@keyframes waveB{idx}{{0%{{transform:translateX(-50%)}}100%{{transform:translateX(0)}}}}'
            f'@keyframes risein{idx}{{0%{{top:100%}}100%{{top:{water_top:.1f}%}}}}'
        )
        card = (
            f'<div style="display:inline-flex;flex-direction:column;align-items:center;margin:0 20px;">'
            f'<div style="position:relative;width:155px;height:155px;border-radius:50%;overflow:hidden;'
            f'border:4px solid {ct};box-shadow:0 8px 24px rgba(0,0,0,0.2);'
            f'background:linear-gradient(180deg,#e8f4fd 0%,#d0eaf8 100%);">'
            f'<div style="position:absolute;left:0;right:0;top:{water_top:.1f}%;bottom:0;overflow:hidden;'
            f'animation:risein{idx} 1.2s ease-out both;">'
            f'<svg viewBox="0 0 400 40" preserveAspectRatio="none" '
            f'style="position:absolute;top:-20px;left:0;width:800px;height:40px;'
            f'animation:waveA{idx} {speed1}s linear infinite;">'
            f'<path d="M0,20 C50,2 100,38 150,20 C200,2 250,38 300,20 C350,2 400,38 400,20 L400,40 L0,40 Z" fill="{c1}"/>'
            f'</svg>'
            f'<svg viewBox="0 0 400 40" preserveAspectRatio="none" '
            f'style="position:absolute;top:-12px;left:0;width:800px;height:40px;opacity:0.6;'
            f'animation:waveB{idx} {speed2}s linear infinite;">'
            f'<path d="M0,20 C50,38 100,2 150,20 C200,38 250,2 300,20 C350,38 400,2 400,20 L400,40 L0,40 Z" fill="{c2}"/>'
            f'</svg>'
            f'<div style="position:absolute;top:28px;left:0;right:0;bottom:0;background:{c1};"></div>'
            f'</div>'
            f'<div style="position:absolute;top:50%;left:50%;transform:translate(-50%,-50%);'
            f'font-size:1.7rem;font-weight:900;color:#fff;'
            f'text-shadow:0 2px 8px rgba(0,0,0,0.5);z-index:10;white-space:nowrap;">'
            f'{pct:.1f}%</div>'
            f'</div>'
            f'<div style="margin-top:12px;font-size:1rem;font-weight:700;color:#1a1a2e;">{name}</div>'
            f'</div>'
        )
        cards.append(card)
    html = (
        f'<style>{keyframes}</style>'
        f'<div style="display:flex;flex-wrap:wrap;justify-content:center;'
        f'align-items:flex-end;gap:10px;padding:24px 0 16px;">'
        + ''.join(cards) + '</div>'
    )
    st.markdown(html, unsafe_allow_html=True)

# ── 加载原始数据 ──
df_raw = load_raw()

# ── Sidebar ──
with st.sidebar:
    st.markdown("## 🏨 功能导航")
    st.markdown("---")
    page = st.radio("模块",
        ["📊 数据总览","🔍 需求分析","🤖 模型训练与评估","📈 需求预测","🎯 决策看板","💾 结果导出","📖 系统说明"],
        label_visibility='collapsed')
    st.markdown("---")
    st.markdown("**🔧 数据筛选**")
    def opts(col):
        return ['全部']+sorted(df_raw[col].dropna().unique().tolist()) if col in df_raw.columns else ['全部']
    sel_hotel  = st.selectbox('酒店类型', opts('酒店类型'))
    sel_season = st.selectbox('季节',     opts('季节'))
    sel_cust   = st.selectbox('客户类型', opts('客户类型'))
    st.markdown("---")
    st.caption("© 2024 酒店需求预测系统 v2.0")

df = df_raw.copy()
if sel_hotel  != '全部' and '酒店类型' in df.columns: df = df[df['酒店类型']  == sel_hotel]
if sel_season != '全部' and '季节'    in df.columns: df = df[df['季节']     == sel_season]
if sel_cust   != '全部' and '客户类型' in df.columns: df = df[df['客户类型'] == sel_cust]

st.markdown('<div class="sys-header"><h1>🏨 酒店预订需求分析与预测系统</h1><p>基于机器学习 · 呼和浩特酒店数据集 · 多维分析 · 智能预测 · 决策支持</p></div>', unsafe_allow_html=True)

# ════════════════ ① 数据总览 ════════════════
if page == "📊 数据总览":
    cancel_rate = df['是否取消'].mean()*100 if '是否取消' in df.columns else 0
    avg_price   = df['日均房价'].mean()     if '日均房价' in df.columns else 0
    avg_adv     = df['提前预订天数'].mean() if '提前预订天数' in df.columns else 0
    c1,c2,c3,c4,c5 = st.columns(5)
    c1.metric("总记录数",f"{len(df):} 条"); c2.metric("字段数",f"{len(df.columns)} 个")
    c3.metric("取消率",f"{cancel_rate:.1f}%")
    c4.metric("日均房价",f"¥{avg_price:.0f}"); c5.metric("平均提前预订",f"{avg_adv:.1f} 天")

    t1,t2,t3 = st.tabs(["📋 数据预览与统计","📊 特征分布","🔗 相关性热力图"])
    with t1:
        section("原始数据预览（前100行）")
        st.dataframe(df.head(100), use_container_width=True, height=360)
        section("描述性统计")
        desc = c_desc(df)
        desc.columns = [c.replace('count','计数').replace('mean','均值').replace('std','标准差')
            .replace('min','最小值').replace('25%','25%分位').replace('50%','中位数')
            .replace('75%','75%分位').replace('max','最大值') for c in desc.columns]
        st.dataframe(desc, use_container_width=True)
        section("缺失值 / 重复值检查")
        mdf = c_miss(df)
        if mdf.empty: alert("✅ 无缺失值，数据质量良好")
        else: st.dataframe(mdf, use_container_width=True)
        dup = df.duplicated().sum()
        if dup==0: alert("✅ 无重复行")
        else: alert(f"⚠️ 检测到 {dup} 条重复行","warn")

    with t2:
        num_cols=[c for c in df.select_dtypes(include=np.number).columns
                  if c not in ["是否取消","是否节假日","是否周末","是否草原旺季","是否旅游高峰","含早餐","季度_num","入住月份","入住周几","床位数"]]
        cat_cols=[c for c in ["酒店类型","季节","房型","预订渠道","客户类型"] if c in df.columns]
        ca,cb=st.columns(2)
        with ca:
            section("数值型特征分布")
            if num_cols:
                sel_n=st.selectbox("选择数值字段",num_cols)
                fig,axes=plt.subplots(1,2,figsize=(9,3.6))
                axes[0].hist(df[sel_n].dropna(),bins=30,color=PAL[0],edgecolor="white",alpha=.85)
                axes[0].set_title(f"{sel_n} 分布",fontsize=11); axes[0].grid(alpha=.3)
                axes[1].boxplot(df[sel_n].dropna(),patch_artist=True,
                    boxprops=dict(facecolor=PAL[1],alpha=.7),medianprops=dict(color="white",linewidth=2),
                    flierprops=dict(marker="o",color=PAL[2],alpha=.4,markersize=4))
                axes[1].set_title(f"{sel_n} 箱线图",fontsize=11); axes[1].grid(alpha=.3)
                plt.tight_layout(); st.pyplot(fig,use_container_width=True); plt.close(fig)
        with cb:
            section("分类型特征分布")
            if cat_cols:
                sel_c=st.selectbox("选择分类字段",cat_cols)
                vc=df[sel_c].value_counts().head(12)
                fig,ax=plt.subplots(figsize=(6,3.8))
                bars=ax.barh(vc.index[::-1].astype(str),vc.values[::-1],color=PAL[:len(vc)][::-1],alpha=.85)
                for bar,v in zip(bars,vc.values[::-1]):
                    ax.text(bar.get_width()+max(vc.values)*0.01,bar.get_y()+bar.get_height()/2,str(v),va="center",fontsize=9)
                ax.set_title(f"{sel_c} 分布",fontsize=11); ax.grid(alpha=.3,axis="x")
                plt.tight_layout(); st.pyplot(fig,use_container_width=True); plt.close(fig)

        section("变量关系散点图")
        sample_df = c_scatter(df)
        fig_sc, axes_sc = plt.subplots(1, 2, figsize=(12, 4.5))
        has_sc = False
        if "日均房价" in df.columns and "总消费" in df.columns:
            sc1 = axes_sc[0].scatter(sample_df["日均房价"],sample_df["总消费"],alpha=0.5,
                c=sample_df["入住晚数"] if "入住晚数" in sample_df.columns else PAL[0],cmap="viridis",s=28)
            axes_sc[0].set_xlabel("日均房价（元）"); axes_sc[0].set_ylabel("总消费（元）")
            axes_sc[0].set_title("日均房价 vs 总消费散点图",fontsize=11); axes_sc[0].grid(alpha=.3)
            if "入住晚数" in sample_df.columns: plt.colorbar(sc1, ax=axes_sc[0], label="入住晚数")
            has_sc = True
        else:
            axes_sc[0].axis("off"); axes_sc[0].text(0.5,0.5,"缺少 日均房价/总消费 字段",ha="center",va="center")
        if "提前预订天数" in df.columns and "入住晚数" in df.columns:
            sc2 = axes_sc[1].scatter(sample_df["提前预订天数"],sample_df["入住晚数"],alpha=0.5,
                c=sample_df["日均房价"] if "日均房价" in sample_df.columns else PAL[1],cmap="plasma",s=28)
            axes_sc[1].set_xlabel("提前预订天数"); axes_sc[1].set_ylabel("入住晚数")
            axes_sc[1].set_title("提前预订天数 vs 入住晚数散点图",fontsize=11); axes_sc[1].grid(alpha=.3)
            if "日均房价" in sample_df.columns: plt.colorbar(sc2, ax=axes_sc[1], label="日均房价（元）")
            has_sc = True
        else:
            axes_sc[1].axis("off"); axes_sc[1].text(0.5,0.5,"缺少 提前预订天数/入住晚数 字段",ha="center",va="center")
        if has_sc:
            plt.tight_layout(); st.pyplot(fig_sc, use_container_width=True)
        plt.close(fig_sc)

    with t3:
        corr, hc = c_corr(df)
        if corr is not None:
            fig,ax=plt.subplots(figsize=(10,7))
            sns.heatmap(corr,annot=True,fmt=".2f",cmap="coolwarm",center=0,square=True,linewidths=.5,ax=ax,cbar_kws={"label":"相关系数","shrink":.8})
            ax.set_title("数值特征相关性热力图",fontsize=14,fontweight="bold")
            plt.tight_layout(); st.pyplot(fig,use_container_width=True); plt.close(fig)

# ════════════════ ② 需求分析 ════════════════
elif page == "🔍 需求分析":
    section("多维度需求分析")
    tT,tU,tH,tE = st.tabs(["⏰ 时间维度","👥 用户维度","🏨 酒店维度","🌍 外部环境"])

    with tT:
        section("时间维度需求分析")
        daily = build_daily(df)
        fig,ax=plt.subplots(figsize=(14,4))
        ax.plot(daily["入住日期"],daily["日预订量"],linewidth=1.8,color=PAL[0],alpha=.85)
        ax.fill_between(daily["入住日期"],daily["日预订量"],alpha=.15,color=PAL[0])
        if "过去7天均值" in daily.columns:
            ax.plot(daily["入住日期"],daily["过去7天均值"],linewidth=1.5,color=PAL[1],linestyle="--",label="7天均线")
        ax.set_title("日预订量时间趋势",fontsize=13,fontweight="bold")
        ax.set_xlabel("日期"); ax.set_ylabel("日预订量"); ax.legend(); ax.grid(alpha=.3)
        plt.xticks(rotation=30); plt.tight_layout()
        st.pyplot(fig,use_container_width=True); plt.close(fig)

        col1,col2=st.columns(2)
        with col1:
            section("月度预订量 vs 取消率")
            mdata = c_monthly(df)
            if mdata is not None:
                fig,ax1=plt.subplots(figsize=(7,4)); ax2=ax1.twinx()
                ax1.bar(mdata["入住月份"],mdata["预订量"],color=PAL[0],alpha=.75)
                ax2.plot(mdata["入住月份"],mdata["取消率"]*100,color=PAL[1],marker="o",linewidth=2)
                ax1.set_xlabel("月份"); ax1.set_ylabel("预订量",color=PAL[0]); ax2.set_ylabel("取消率(%)",color=PAL[1])
                ax1.set_title("月度预订量与取消率",fontsize=12,fontweight="bold"); ax1.grid(alpha=.3)
                plt.tight_layout(); st.pyplot(fig,use_container_width=True); plt.close(fig)
        with col2:
            section("周内预订分布")
            wdata = c_weekly(df)
            if wdata is not None:
                wnames=["周一","周二","周三","周四","周五","周六","周日"]
                fig,ax=plt.subplots(figsize=(7,4))
                clrs=[PAL[2] if i>=5 else PAL[0] for i in wdata.index]
                ax.bar([wnames[i] for i in wdata.index],wdata.values,color=clrs,alpha=.85)
                ax.set_title("周内预订量分布",fontsize=12,fontweight="bold"); ax.set_ylabel("预订量"); ax.grid(alpha=.3,axis="y")
                plt.tight_layout(); st.pyplot(fig,use_container_width=True); plt.close(fig)
        col3,col4=st.columns(2)
        with col3:
            section("季节预订量")
            sdata = c_season(df)
            if sdata is not None:
                fig,ax=plt.subplots(figsize=(6,4))
                bars=ax.bar(sdata["季节"].astype(str),sdata["预订量"],color=PAL[:len(sdata)],alpha=.85)
                for bar,v in zip(bars,sdata["预订量"]): ax.text(bar.get_x()+bar.get_width()/2,v+5,str(v),ha="center",fontsize=9)
                ax.set_title("各季节预订量",fontsize=12,fontweight="bold"); ax.set_ylabel("预订量"); ax.grid(alpha=.3,axis="y")
                plt.tight_layout(); st.pyplot(fig,use_container_width=True); plt.close(fig)
        with col4:
            section("节假日对比")
            hdata = c_holiday(df)
            if hdata is not None:
                v0=hdata.loc[hdata["是否节假日"]==0,"预订量"].values; v1=hdata.loc[hdata["是否节假日"]==1,"预订量"].values
                p0=hdata.loc[hdata["是否节假日"]==0,"均价"].values; p1=hdata.loc[hdata["是否节假日"]==1,"均价"].values
                vb=[v0[0] if len(v0) else 0,v1[0] if len(v1) else 0]
                vp=[p0[0] if len(p0) else 0,p1[0] if len(p1) else 0]
                fig,axes=plt.subplots(1,2,figsize=(7,4))
                axes[0].bar(["非节假日","节假日"],vb,color=[PAL[0],PAL[2]],alpha=.85)
                axes[0].set_title("节假日预订量",fontsize=11,fontweight="bold"); axes[0].set_ylabel("预订量"); axes[0].grid(alpha=.3,axis="y")
                axes[1].bar(["非节假日","节假日"],vp,color=[PAL[3],PAL[1]],alpha=.85)
                axes[1].set_title("节假日均价",fontsize=11,fontweight="bold"); axes[1].set_ylabel("日均房价(元)"); axes[1].grid(alpha=.3,axis="y")
                plt.tight_layout(); st.pyplot(fig,use_container_width=True); plt.close(fig)

    with tU:
        section("用户维度需求分析")
        cdata, chdata = c_cust_channel(df)
        col1,col2=st.columns(2)
        with col1:
            if cdata is not None:
                fig,ax=plt.subplots(figsize=(7,4))
                bars=ax.bar(cdata["客户类型"].astype(str),cdata["预订量"],color=PAL[:len(cdata)],alpha=.85)
                for bar,v in zip(bars,cdata["预订量"]): ax.text(bar.get_x()+bar.get_width()/2,v+5,str(v),ha="center",fontsize=9)
                ax.set_title("不同客户类型预订量",fontsize=12,fontweight="bold"); ax.set_ylabel("预订量"); ax.grid(alpha=.3,axis="y")
                plt.tight_layout(); st.pyplot(fig,use_container_width=True); plt.close(fig)
        with col2:
            if chdata is not None:
                fig,ax=plt.subplots(figsize=(7,4))
                bars=ax.barh(chdata.index[::-1].astype(str),chdata.values[::-1],color=PAL[:len(chdata)][::-1],alpha=.85)
                for bar,v in zip(bars,chdata.values[::-1]): ax.text(v+max(chdata.values)*0.01,bar.get_y()+bar.get_height()/2,str(v),va="center",fontsize=9)
                ax.set_title("预订渠道分布",fontsize=12,fontweight="bold"); ax.set_xlabel("预订量"); ax.grid(alpha=.3,axis="x")
                plt.tight_layout(); st.pyplot(fig,use_container_width=True); plt.close(fig)
        pivot = c_cust_season_pivot(df)
        if pivot is not None:
            section("客户类型 × 季节 热力图")
            fig,ax=plt.subplots(figsize=(9,4))
            sns.heatmap(pivot,annot=True,fmt='d',cmap='YlOrRd',ax=ax,linewidths=.5)
            ax.set_title('客户类型×季节预订热力图',fontsize=12,fontweight='bold')
            plt.tight_layout(); st.pyplot(fig,use_container_width=True); plt.close(fig)

    with tH:
        section("酒店维度需求分析")
        htd, rtd, pdata = c_hotel_room(df)
        col1,col2=st.columns(2)
        with col1:
            if htd is not None:
                fig,ax=plt.subplots(figsize=(7,4))
                bars=ax.bar(htd['酒店类型'].astype(str),htd['预订量'],color=PAL[:len(htd)],alpha=.85)
                for bar,v in zip(bars,htd['预订量']): ax.text(bar.get_x()+bar.get_width()/2,v+5,str(v),ha='center',fontsize=9)
                ax.set_title('不同酒店类型预订量',fontsize=12,fontweight='bold'); ax.set_ylabel('预订量'); ax.grid(alpha=.3,axis='y')
                plt.tight_layout(); st.pyplot(fig,use_container_width=True); plt.close(fig)
        with col2:
            if rtd is not None:
                fig,ax=plt.subplots(figsize=(7,4))
                bars=ax.barh(rtd.index[::-1].astype(str),rtd.values[::-1],color=PAL[:len(rtd)][::-1],alpha=.85)
                for bar,v in zip(bars,rtd.values[::-1]): ax.text(v+max(rtd.values)*0.01,bar.get_y()+bar.get_height()/2,str(v),va='center',fontsize=9)
                ax.set_title('房型预订量分布',fontsize=12,fontweight='bold'); ax.set_xlabel('预订量'); ax.grid(alpha=.3,axis='x')
                plt.tight_layout(); st.pyplot(fig,use_container_width=True); plt.close(fig)
        if pdata is not None:
            section("价格分档分布")
            fig,ax=plt.subplots(figsize=(8,3.5))
            bars=ax.bar(pdata.index.astype(str),pdata.values,color=PAL[:len(pdata)],alpha=.85)
            for bar,v in zip(bars,pdata.values): ax.text(bar.get_x()+bar.get_width()/2,v+5,str(v),ha='center',fontsize=9)
            ax.set_title('价格分档预订量',fontsize=12,fontweight='bold'); ax.set_ylabel('预订量'); ax.grid(alpha=.3,axis='y')
            plt.tight_layout(); st.pyplot(fig,use_container_width=True); plt.close(fig)

    with tE:
        section("外部环境维度需求分析")
        pkd, tpd = c_env(df)
        col1,col2=st.columns(2)
        with col1:
            if pkd is not None:
                fig,axs=plt.subplots(1,2,figsize=(7,4))
                axs[0].bar(['非旺季','旺季'],pkd['预订量'].values,color=[PAL[0],PAL[2]],alpha=.85)
                axs[0].set_title('草原旺季预订量',fontsize=11,fontweight='bold'); axs[0].grid(alpha=.3,axis='y')
                axs[1].bar(['非旺季','旺季'],pkd['均价'].values,color=[PAL[3],PAL[1]],alpha=.85)
                axs[1].set_title('草原旺季均价',fontsize=11,fontweight='bold'); axs[1].grid(alpha=.3,axis='y')
                plt.tight_layout(); st.pyplot(fig,use_container_width=True); plt.close(fig)
        with col2:
            if tpd is not None:
                fig,axs=plt.subplots(1,2,figsize=(7,4))
                axs[0].bar(['非高峰','高峰'],tpd['预订量'].values,color=[PAL[0],PAL[4]],alpha=.85)
                axs[0].set_title('旅游高峰预订量',fontsize=11,fontweight='bold'); axs[0].grid(alpha=.3,axis='y')
                axs[1].bar(['非高峰','高峰'],tpd['均价'].values,color=[PAL[3],PAL[6]],alpha=.85)
                axs[1].set_title('旅游高峰均价',fontsize=11,fontweight='bold'); axs[1].grid(alpha=.3,axis='y')
                plt.tight_layout(); st.pyplot(fig,use_container_width=True); plt.close(fig)

# ════════════════ ③ 模型训练与评估 ════════════════
elif page == "🤖 模型训练与评估":
    section("机器学习建模")
    alert("⚠️ 点击下方按钮开始训练，首次训练约5-15秒，请稍候。","warn")
    tab_clf, tab_reg = st.tabs(["🎯 分类模型（取消预测）","📉 回归模型（预订量预测）"])

    with tab_clf:
        section("预订取消预测 - 分类模型对比")
        run_clf = st.button("🚀 开始训练分类模型", type="primary")
        if run_clf:
            if "是否取消" not in df.columns:
                alert("❌ 数据中未找到 '是否取消' 字段","danger")
            else:
                with st.spinner("正在训练分类模型..."):
                    df2 = df.copy()
                    for c in ["入住日期","退房日期"]:
                        if c in df2.columns:
                            df2[c] = pd.to_datetime(df2[c], errors="coerce")
                            df2[c+"_月"] = df2[c].dt.month
                            df2[c+"_周几"] = df2[c].dt.weekday
                            df2 = df2.drop(columns=[c])
                    excl = ["是否取消","预订编号","取消原因"]
                    feat = [c for c in df2.columns if c not in excl]
                    X = df2[feat]; y = df2["是否取消"]
                    cat = [c for c in X.columns if X[c].dtype.name in ["object","category"]]
                    num = [c for c in X.columns if c not in cat]
                    pre = ColumnTransformer([
                        ("n", Pipeline([("s", StandardScaler())]), num),
                        ("c", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat)
                    ])
                    if len(X) > 2000:
                        X_s,_,y_s,_ = train_test_split(X,y,train_size=2000,random_state=42,stratify=y)
                    else:
                        X_s,y_s = X,y
                    Xtr,Xte,ytr,yte = train_test_split(X_s,y_s,test_size=0.2,random_state=42,stratify=y_s)
                    models = {
                        "逻辑回归": LogisticRegression(max_iter=200,class_weight="balanced",n_jobs=-1,random_state=42,solver="saga",tol=0.01),
                        "随机森林": RandomForestClassifier(n_estimators=50,class_weight="balanced",random_state=42,n_jobs=-1,max_depth=8,min_samples_leaf=5),
                        "梯度提升": GradientBoostingClassifier(random_state=42,n_estimators=50,subsample=0.6,max_depth=4,min_samples_leaf=10),
                    }
                    if HAS_XGB:
                        models["XGBoost"] = XGBClassifier(n_estimators=50,max_depth=3,learning_rate=0.2,subsample=0.6,
                            colsample_bytree=0.7,random_state=42,n_jobs=-1,eval_metric="auc",verbosity=0,tree_method="hist")
                    results=[]; roc_data={}
                    for name, mdl in models.items():
                        pipe = Pipeline([("p",pre),("m",mdl)])
                        pipe.fit(Xtr,ytr)
                        ypred = pipe.predict(Xte)
                        yscore = pipe.predict_proba(Xte)[:,1]
                        auc = roc_auc_score(yte,yscore)
                        fpr,tpr,_ = roc_curve(yte,yscore)
                        roc_data[name]=(fpr,tpr,auc)
                        results.append({"模型":name,
                            "准确率":round(accuracy_score(yte,ypred),4),
                            "精确率":round(precision_score(yte,ypred,zero_division=0),4),
                            "召回率":round(recall_score(yte,ypred,zero_division=0),4),
                            "F1":round(f1_score(yte,ypred,zero_division=0),4),
                            "ROC_AUC":round(auc,4)})
                    res_df = pd.DataFrame(results).sort_values("ROC_AUC",ascending=False)
                    st.success("✅ 分类模型训练完成！")
                    section("模型性能对比")
                    st.dataframe(res_df.set_index("模型"), use_container_width=True)
                    fig,ax=plt.subplots(figsize=(8,5))
                    for name,(fpr,tpr,auc) in roc_data.items():
                        ax.plot(fpr,tpr,linewidth=2,label=f"{name} (AUC={auc:.3f})")
                    ax.plot([0,1],[0,1],"k--",alpha=.4,label="随机分类器")
                    ax.set_xlabel("假阳性率"); ax.set_ylabel("真正率")
                    ax.set_title("ROC曲线对比",fontsize=13,fontweight="bold")
                    ax.legend(fontsize=9); ax.grid(alpha=.3)
                    plt.tight_layout(); st.pyplot(fig,use_container_width=True); plt.close(fig)
                    fig,ax=plt.subplots(figsize=(10,4))
                    metrics_show=["准确率","精确率","召回率","F1","ROC_AUC"]
                    x=np.arange(len(res_df)); w=0.15
                    for i,m in enumerate(metrics_show):
                        ax.bar(x+i*w,res_df[m],w,label=m,color=PAL[i],alpha=.85)
                    ax.set_xticks(x+w*2); ax.set_xticklabels(res_df["模型"],rotation=10)
                    ax.set_title("各模型性能指标对比",fontsize=12,fontweight="bold")
                    ax.legend(fontsize=8); ax.grid(alpha=.3,axis="y"); ax.set_ylim(0,1.1)
                    plt.tight_layout(); st.pyplot(fig,use_container_width=True); plt.close(fig)
                    labels_r=["准确率","精确率","召回率","F1","ROC_AUC"]
                    angles=np.linspace(0,2*np.pi,len(labels_r),endpoint=False).tolist(); angles+=angles[:1]
                    fig,ax=plt.subplots(figsize=(6,6),subplot_kw=dict(polar=True))
                    for i,row in res_df.iterrows():
                        vals=[row[l] for l in labels_r]; vals+=vals[:1]
                        ax.plot(angles,vals,linewidth=2,label=row["模型"])
                        ax.fill(angles,vals,alpha=.1)
                    ax.set_thetagrids(np.degrees(angles[:-1]),labels_r)
                    ax.set_title("模型性能雷达图",fontsize=12,fontweight="bold",pad=15)
                    ax.legend(loc="upper right",bbox_to_anchor=(1.3,1.1),fontsize=9)
                    plt.tight_layout(); st.pyplot(fig,use_container_width=True); plt.close(fig)
                    best_name = res_df.iloc[0]["模型"]
                    best_pipe = Pipeline([("p",pre),("m",models[best_name])])
                    best_pipe.fit(X,y)
                    joblib.dump(best_pipe, os.path.join(BASE_DIR,'best_clf_model.pkl'))
                    joblib.dump(feat, os.path.join(BASE_DIR,'clf_features.pkl'))
                    load_reg_model_cached.clear()
                    alert(f"✅ 最优分类模型 [{best_name}] 已保存为 best_clf_model.pkl")
        else:
            alert("ℹ️ 点击上方按钮开始训练分类模型")

    with tab_reg:
        section("日预订量预测 - 回归模型对比")
        run_reg = st.button("🚀 开始训练回归模型", type="primary")
        if run_reg:
            with st.spinner("正在训练回归模型..."):
                daily = build_daily(df)
                y_reg = daily["日预订量"]
                X_reg = daily.drop(columns=["日预订量","入住日期"])
                cat_r = [c for c in X_reg.columns if X_reg[c].dtype.name in ["object","category"]]
                num_r = [c for c in X_reg.columns if c not in cat_r]
                pre_r = ColumnTransformer([
                    ("n", Pipeline([("s",StandardScaler())]), num_r),
                    ("c", OneHotEncoder(handle_unknown="ignore",sparse_output=False), cat_r)
                ])
                Xtr_r,Xte_r,ytr_r,yte_r = train_test_split(X_reg,y_reg,test_size=0.2,random_state=42)
                reg_models = {
                    "随机森林回归": RandomForestRegressor(n_estimators=50,random_state=42,n_jobs=-1,max_depth=8,min_samples_leaf=5),
                    "梯度提升回归": GradientBoostingRegressor(n_estimators=50,random_state=42,subsample=0.6,max_depth=4,min_samples_leaf=10),
                }
                if HAS_XGB:
                    reg_models["XGBoost回归"] = XGBRegressor(n_estimators=50,max_depth=3,learning_rate=0.2,
                        subsample=0.6,random_state=42,n_jobs=-1,verbosity=0,tree_method="hist")
                reg_results=[]; reg_preds={}
                for name,mdl in reg_models.items():
                    pipe = Pipeline([("p",pre_r),("m",mdl)])
                    pipe.fit(Xtr_r,ytr_r)
                    ypred = pipe.predict(Xte_r)
                    mae  = mean_absolute_error(yte_r,ypred)
                    rmse = np.sqrt(mean_squared_error(yte_r,ypred))
                    mape = np.mean(np.abs((yte_r-ypred)/(yte_r+1e-6)))*100
                    r2   = r2_score(yte_r,ypred)
                    reg_results.append({"模型":name,"MAE":round(mae,3),"RMSE":round(rmse,3),
                        "MAPE(%)": round(mape,2),"R²":round(r2,4)})
                    reg_preds[name]=(yte_r.reset_index(drop=True), pd.Series(ypred))
                reg_df = pd.DataFrame(reg_results).sort_values("RMSE")
                st.success("✅ 回归模型训练完成！")
                section("回归模型性能对比")
                st.dataframe(reg_df.set_index("模型"), use_container_width=True)
                best_rname = reg_df.iloc[0]["模型"]
                y_true_r, y_pred_r = reg_preds[best_rname]
                fig,axes=plt.subplots(1,2,figsize=(14,4))
                n_show=min(100,len(y_true_r))
                axes[0].plot(y_true_r.values[:n_show],label="真实值",marker="o",markersize=3,alpha=.8,color=PAL[0])
                axes[0].plot(y_pred_r.values[:n_show],label="预测值",marker="s",markersize=3,alpha=.8,color=PAL[1])
                axes[0].set_title(f"{best_rname} 真实 vs 预测（前{n_show}个样本）",fontsize=11,fontweight="bold")
                axes[0].legend(); axes[0].grid(alpha=.3)
                resid = y_true_r - y_pred_r
                axes[1].hist(resid,bins=25,color=PAL[2],edgecolor="white",alpha=.85)
                axes[1].axvline(0,color="red",linestyle="--",linewidth=1.5)
                axes[1].set_title(f"{best_rname} 残差分布",fontsize=11,fontweight="bold"); axes[1].grid(alpha=.3)
                plt.tight_layout(); st.pyplot(fig,use_container_width=True); plt.close(fig)
                best_rpipe = Pipeline([("p",pre_r),("m",reg_models[best_rname])])
                best_rpipe.fit(X_reg,y_reg)
                joblib.dump(best_rpipe, os.path.join(BASE_DIR,'best_reg_model.pkl'))
                joblib.dump(list(X_reg.columns), os.path.join(BASE_DIR,'reg_features.pkl'))
                load_reg_model_cached.clear()
                c_7day_preds.clear()
                alert(f"✅ 最优回归模型 [{best_rname}] 已保存为 best_reg_model.pkl")
        else:
            alert("ℹ️ 点击上方按钮开始训练回归模型")

# ════════════════ ④ 需求预测 ════════════════
elif page == "📈 需求预测":
    section("多周期需求预测")
    daily = build_daily(df)
    tab_short, tab_mid, tab_custom = st.tabs(["⏱️ 短期（1-7天）","📅 中期（月度）","🎯 自定义场景预测"])

    with tab_short:
        section("未来7天预订量预测")
        pred_csv = os.path.join(BASE_DIR,'未来一周预测结果.csv')
        model_r, feat_r = load_reg_model_cached()
        if model_r is None:
            alert("⚠️ 请先在【模型训练与评估】页面训练回归模型","warn")
        else:
            pred_df = c_7day_preds(daily)
            if pred_df is None:
                alert("⚠️ 预测失败，请重新训练模型","warn")
            else:
                pred_df.to_csv(pred_csv, index=False, encoding='utf-8-sig')
                st.dataframe(pred_df, use_container_width=True)
                fig,ax=plt.subplots(figsize=(10,4))
                ax.plot(pred_df['日期'],pred_df['预测预订量'],marker='o',linewidth=2.2,color=PAL[0],markersize=7)
                ax.fill_between(range(len(pred_df)),pred_df['预测预订量']*0.85,pred_df['预测预订量']*1.15,
                    alpha=.15,color=PAL[0],label='±15% 置信区间')
                ax.set_title('未来7天预订量预测',fontsize=13,fontweight='bold')
                ax.set_xlabel('日期'); ax.set_ylabel('预测预订量')
                ax.set_xticks(range(len(pred_df))); ax.set_xticklabels(pred_df['日期'],rotation=30)
                ax.legend(); ax.grid(alpha=.3)
                plt.tight_layout(); st.pyplot(fig,use_container_width=True); plt.close(fig)
                fig2,ax2=plt.subplots(figsize=(10,4))
                bars=ax2.bar(pred_df['日期'],pred_df['预测预订量'],color=PAL[:len(pred_df)],alpha=.85)
                for bar,v in zip(bars,pred_df['预测预订量']):
                    ax2.text(bar.get_x()+bar.get_width()/2,v+0.1,f'{v:.1f}',ha='center',fontsize=9)
                ax2.set_title('未来7天预订量预测（柱状图）',fontsize=13,fontweight='bold')
                ax2.set_xlabel('日期'); ax2.set_ylabel('预测预订量'); ax2.grid(alpha=.3,axis='y')
                plt.xticks(rotation=30); plt.tight_layout(); st.pyplot(fig2,use_container_width=True); plt.close(fig2)

    with tab_mid:
        section("月度预订量趋势预测")
        monthly, avg = c_monthly_trend(df)
        if monthly is not None:
            fig,ax=plt.subplots(figsize=(12,5))
            ax.bar(monthly['月份'],monthly['实际预订量'],color=PAL[0],alpha=.7,label='实际预订量')
            ax.plot(monthly['月份'],monthly['趋势线'],color=PAL[1],linewidth=2.5,marker='D',markersize=6,label='趋势线')
            ax.axhline(avg,color=PAL[2],linestyle='--',linewidth=1.5,label=f'年均线({avg:.0f})')
            ax.set_xlabel('月份'); ax.set_ylabel('预订量'); ax.set_xticks(monthly['月份'])
            ax.set_title('月度预订量趋势分析',fontsize=13,fontweight='bold')
            ax.legend(); ax.grid(alpha=.3,axis='y')
            plt.tight_layout(); st.pyplot(fig,use_container_width=True); plt.close(fig)
            peak_month = monthly.loc[monthly['实际预订量'].idxmax(),'月份']
            low_month  = monthly.loc[monthly['实际预订量'].idxmin(),'月份']
            col1,col2,col3 = st.columns(3)
            col1.metric('需求峰值月份', f'{peak_month}月')
            col2.metric('需求低谷月份', f'{low_month}月')
            col3.metric('月均预订量', f'{avg:.0f} 单')

    with tab_custom:
        section("自定义场景预测")
        st.info("💡 输入场景特征，模型实时预测预订需求")
        c1,c2,c3=st.columns(3)
        with c1:
            p_month   = st.selectbox('月份', list(range(1,13)), index=6)
            p_weekend = st.selectbox('是否周末', ['工作日','周末'])
            p_holiday = st.selectbox('是否节假日', ['否','是'])
        with c2:
            p_price   = st.number_input('日均房价(元)', min_value=50, max_value=2000, value=400, step=50)
            p_advance = st.number_input('提前预订天数', min_value=0, max_value=365, value=14)
            p_nights  = st.number_input('入住晚数', min_value=1, max_value=30, value=2)
        with c3:
            p_guests  = st.number_input('客人数', min_value=1, max_value=10, value=2)
            p_peak    = st.selectbox('是否草原旺季', ['否','是'])
            p_tour    = st.selectbox('是否旅游高峰', ['否','是'])
        if st.button('📊 预测需求', type='primary'):
            model_r2, feat_r2 = load_reg_model_cached()
            if model_r2 is None:
                alert('⚠️ 请先训练回归模型','warn')
            else:
                row={c:daily[c].mean() if c in daily.columns else 0 for c in feat_r2}
                row.update({'月':p_month,'是否周末':1 if p_weekend=='周末' else 0,
                    '是否节假日':1 if p_holiday=='是' else 0,'日均房价':p_price,
                    '提前预订天数':p_advance,'入住晚数':p_nights,'客人数':p_guests,
                    '是否草原旺季':1 if p_peak=='是' else 0,'是否旅游高峰':1 if p_tour=='是' else 0,
                    '季度':(p_month-1)//3+1,'周几':5 if p_weekend=='周末' else 1})
                for w in [7,14,30]:
                    k=f'过去{w}天均值'
                    if k in feat_r2: row[k]=daily['日预订量'].tail(w).mean()
                try:
                    pred_val=float(model_r2.predict(pd.DataFrame([row]))[0])
                    avg_d=daily['日预订量'].mean()
                    diff_pct=(pred_val-avg_d)/avg_d*100
                    st.markdown(f'<div class="decision-box"><h3>📊 预测日预订量：{pred_val:.1f} 单</h3>'
                        f'<p>对比日均水平（{avg_d:.1f}单）：{"📈" if diff_pct>0 else "📉"} {diff_pct:+.1f}%</p></div>',
                        unsafe_allow_html=True)
                    high_season = p_peak=='是' or p_tour=='是' or p_holiday=='是'
                    sugg_price = p_price*1.15 if high_season else p_price*0.95
                    st.markdown(f'<div class="decision-box">💰 <b>定价建议：</b>推荐房价 ¥{sugg_price:.0f}（{"旺季上浮15%" if high_season else "平季下调5%优化上座率"}）<br>'
                        f'📦 <b>库存建议：</b>建议备货 {int(pred_val*1.2)} 间（预留20%缓冲）</div>',unsafe_allow_html=True)
                except Exception as e:
                    alert(f'预测失败：{e}','danger')

# ════ ⑤ 决策看板 ════
elif page == "🎯 决策看板":
    section("智能决策支持看板")
    cr=df['是否取消'].mean() if '是否取消' in df.columns else 0
    ap=df['日均房价'].mean() if '日均房价' in df.columns else 0
    aa=df['提前预订天数'].mean() if '提前预订天数' in df.columns else 0
    section("核心指标水球图")
    gm={'预订完成率':1-cr}
    if '是否节假日' in df.columns: gm['节假日占比']=float(df['是否节假日'].mean())
    if '是否草原旺季' in df.columns: gm['草原旺季占比']=float(df['是否草原旺季'].mean())
    if '是否旅游高峰' in df.columns: gm['旅游高峰占比']=float(df['是否旅游高峰'].mean())
    render_liquid_gauges(gm)
    c1,c2,c3=st.columns(3)
    c1.metric('整体取消率',f'{cr*100:.1f}%','请重点关注' if cr>0.3 else '正常')
    c2.metric('日均房价',f'¥{ap:.0f}')
    c3.metric('平均提前预订',f'{aa:.1f}天')
    section("决策建议")
    if cr>0.3: alert(f'⚠️ 取消率 {cr*100:.1f}% 偏高，建议加强预付款政策或推出不可退款特惠价','warn')
    else: alert(f'✅ 取消率 {cr*100:.1f}% 处于健康水平')
    if '是否草原旺季' in df.columns and df['是否草原旺季'].sum()>0:
        pk=df[df['是否草原旺季']==1]['日均房价'].mean()
        of=df[df['是否草原旺季']==0]['日均房价'].mean() if (df['是否草原旺季']==0).sum()>0 else pk
        if of>0: alert(f'📊 草原旺季均价比淡季高 {(pk/of-1)*100:.1f}%，可进一步动态调价提升收益')
    if '预订渠道' in df.columns:
        bc=df.groupby('预订渠道')['预订编号'].count().idxmax()
        alert(f'📣 主要预订渠道：{bc}，建议重点维护该渠道资源')
    if '客户类型' in df.columns and '总消费' in df.columns:
        hv=df.groupby('客户类型')['总消费'].mean().idxmax()
        alert(f'💎 高价值客户群体：{hv}（人均消费最高），建议推出专属权益计划')
    section("多维交叉分析")
    pv = c_decision_pivot(df)
    if pv is not None:
        fig,ax=plt.subplots(figsize=(10,5))
        sns.heatmap(pv,annot=True,fmt='d',cmap='YlOrRd',ax=ax,linewidths=.5,cbar_kws={'label':'预订量'})
        ax.set_title('客户类型 × 酒店类型 预订热力图',fontsize=13,fontweight='bold')
        plt.tight_layout(); st.pyplot(fig,use_container_width=True); plt.close(fig)

# ════ ⑥ 结果导出 ════
elif page == "💾 结果导出":
    section("数据与结果导出")
    t1,t2=st.tabs(["📊 导出数据","📈 导出图表"])
    with t1:
        section("当前筛选数据导出")
        csv=df.to_csv(index=False,encoding='utf-8-sig').encode('utf-8-sig')
        st.download_button('📥 下载筛选后数据（CSV）',csv,'酒店预订数据.csv','text/csv')
        buf=io.BytesIO()
        with pd.ExcelWriter(buf,engine='openpyxl') as w:
            df.to_excel(w,index=False,sheet_name='数据')
            c_desc(df).to_excel(w,sheet_name='统计')
        st.download_button('📥 下载筛选后数据（Excel）',buf.getvalue(),'酒店预订数据.xlsx',
            'application/vnd.openxmlformats-officedocument.spreadsheetml.sheet')
        section("数据预览")
        st.dataframe(df.head(50),use_container_width=True,height=320)
    with t2:
        section("关键图表导出")
        daily=build_daily(df)
        fig,ax=plt.subplots(figsize=(12,4))
        ax.plot(daily['入住日期'],daily['日预订量'],linewidth=2,color=PAL[0])
        ax.fill_between(daily['入住日期'],daily['日预订量'],alpha=.15,color=PAL[0])
        ax.set_title('日预订量时间趋势',fontsize=13,fontweight='bold'); ax.grid(alpha=.3)
        plt.xticks(rotation=30); plt.tight_layout()
        buf2=io.BytesIO(); fig.savefig(buf2,format='png',dpi=150,bbox_inches='tight'); buf2.seek(0)
        st.pyplot(fig,use_container_width=True); plt.close(fig)
        st.download_button('📥 下载趋势图（PNG）',buf2,'日预订量趋势.png','image/png')
        corr, hc = c_corr(df)
        if corr is not None:
            fig2,ax2=plt.subplots(figsize=(9,6))
            sns.heatmap(corr,annot=True,fmt='.2f',cmap='coolwarm',center=0,square=True,linewidths=.5,ax=ax2)
            ax2.set_title('相关性热力图',fontsize=13,fontweight='bold'); plt.tight_layout()
            buf3=io.BytesIO(); fig2.savefig(buf3,format='png',dpi=150,bbox_inches='tight'); buf3.seek(0)
            st.pyplot(fig2,use_container_width=True); plt.close(fig2)
            st.download_button('📥 下载相关性热力图（PNG）',buf3,'相关性热力图.png','image/png')

# ════ ⑦ 系统说明 ════
elif page == "📖 系统说明":
    section("关键代码解释")
    st.markdown("""<style>
    .kcard{background:#fff;border-radius:12px;padding:1.2rem 1.5rem;margin:.8rem 0;
        box-shadow:0 2px 12px rgba(0,0,0,.08);border-top:4px solid #2E86AB;}
    .kcard h4{color:#0f3460;margin:0 0 .5rem;font-size:1rem;}
    .kcard .expl{color:#3d3d3d;font-size:.87rem;line-height:1.8;padding:.4rem .2rem 0;}
    </style>""", unsafe_allow_html=True)
    st.info("以下展示系统中最关键的代码片段，并逐一说明其核心作用与设计原理。")
    with st.expander("📌 1. 数据缓存加载 @st.cache_data", expanded=True):
        st.code("""@st.cache_data(show_spinner=False)
def load_raw():
    df = pd.read_excel('呼和浩特酒店预订数据集_清洗后.xlsx')
    df['入住月份'] = df['入住日期'].dt.month
    df['是否周末'] = df['入住日期'].dt.weekday.isin([5,6]).astype(int)
    return df""", language='python')
        st.markdown("**作用：** `@st.cache_data` 将函数返回值缓存到内存，页面每次重渲染不会重复读取文件，大幅提升响应速度。")
    with st.expander("📌 2. 防数据泄露：rolling + shift(1)"):
        st.code("""for w in [7, 14, 30]:
    d[f'过去{w}天均值'] = (
        d['日预订量'].rolling(w, min_periods=1).mean().shift(1)
    )""", language='python')
        st.markdown("**作用：** `shift(1)` 确保模型预测第N天时只能看到第N-1天及以前的数据，防止数据泄露导致虚假过拟合。")
    with st.expander("📌 3. 机器学习流水线：ColumnTransformer + Pipeline"):
        st.code("""pre = ColumnTransformer([
    ('n', Pipeline([('s', StandardScaler())]),    num_cols),
    ('c', OneHotEncoder(handle_unknown='ignore'), cat_cols),
])
pipe = Pipeline([('p', pre), ('m', RandomForestClassifier())])
pipe.fit(X_train, y_train)
ypred = pipe.predict(X_test)""", language='python')
        st.markdown("**作用：** `Pipeline` 将预处理和模型封装为一体，训练和预测时自动应用相同变换，彻底避免预处理不一致问题。")
    with st.expander("📌 4. 多模型对比 + 自动保存最优"):
        st.code("""for name, model in models.items():
    pipe = Pipeline([('p', pre), ('m', model)])
    pipe.fit(X_train, y_train)
    auc = roc_auc_score(y_test, pipe.predict_proba(X_test)[:,1])
    results.append({'模型': name, 'ROC_AUC': round(auc,4)})
best_name = pd.DataFrame(results).sort_values('ROC_AUC').iloc[-1]['模型']
joblib.dump(best_pipe, 'best_clf_model.pkl')""", language='python')
        st.markdown("**作用：** 循环训练多个模型，按ROC_AUC排序后自动选出最优，用`joblib.dump`序列化保存，下次启动无需重训练。")
    with st.expander("📌 5. 纯CSS水球动画实现"):
        st.code("""keyframes = (
    f'@keyframes waveA{idx}'
    f'{{0%{{transform:translateX(0)}}100%{{transform:translateX(-50%)}}}}'
)
st.markdown(f'<style>{keyframes}</style><div>...</div>', unsafe_allow_html=True)""", language='python')
        st.markdown("**作用：** 纯HTML+CSS+SVG实现水球动画，两组SVG路径错位叠加形成水波感，`position:absolute`控制水位高度对应指标百分比。")
    with st.expander("📌 6. 全模块聚合结果缓存"):
        st.code("""@st.cache_data(show_spinner=False)
def c_monthly(_df):
    return _df.groupby('入住月份').agg(
        预订量=('预订编号','count'),
        取消率=('是否取消','mean')
    ).reset_index()

# 调用时直接复用缓存，切换页面无需重算
mdata = c_monthly(df)""", language='python')
        st.markdown("**作用：** 将所有页面的数据聚合封装为带`@st.cache_data`的函数，侧边栏筛选条件不变时直接复用结果，实现秒级响应。")
    with st.expander("📌 7. 内存文件流导出"):
        st.code("""buf = io.BytesIO()
with pd.ExcelWriter(buf, engine='openpyxl') as writer:
    df.to_excel(writer, index=False, sheet_name='数据')
    df.describe().T.to_excel(writer, sheet_name='统计')
st.download_button(label='📥 下载 Excel', data=buf.getvalue(),
    file_name='酒店预订数据.xlsx')""", language='python')
        st.markdown("**作用：** `io.BytesIO`在内存中创建文件，`pd.ExcelWriter`向其写入多个Sheet，无需写入磁盘，`st.download_button`直接推送给浏览器下载。")
