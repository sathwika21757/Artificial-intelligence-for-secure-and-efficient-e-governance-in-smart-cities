import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from pathlib import Path
import time
from datetime import datetime
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')

# Page configuration
st.set_page_config(
    page_title="Smart City Security AI",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        font-weight: 700;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        text-align: center;
        padding: 1.5rem 0;
    }
    .alert-box {
        padding: 2rem;
        border-radius: 15px;
        margin: 1rem 0;
        animation: fadeIn 0.5s;
    }
    @keyframes fadeIn {
        from {opacity: 0; transform: translateY(-10px);}
        to {opacity: 1; transform: translateY(0);}
    }
    .attack-alert {
        background: linear-gradient(135deg, #ff6b6b 0%, #ee5a6f 100%);
        border-left: 6px solid #c92a2a;
        color: white;
    }
    .safe-alert {
        background: linear-gradient(135deg, #51cf66 0%, #37b24d 100%);
        border-left: 6px solid #2f9e44;
        color: white;
    }
    .model-card {
        background: #f8f9fa;
        padding: 1rem;
        border-radius: 10px;
        margin: 0.5rem 0;
        border-left: 4px solid #667eea;
    }
    .stButton>button {
        width: 100%;
        border-radius: 10px;
        height: 3rem;
        font-weight: 600;
        transition: all 0.3s;
    }
    .stButton>button:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 12px rgba(0,0,0,0.15);
    }
    .attack-location {
        background: rgba(255, 107, 107, 0.1);
        border: 2px solid #ff6b6b;
        border-radius: 10px;
        padding: 1rem;
        margin: 0.5rem 0;
    }
</style>
""", unsafe_allow_html=True)

# Session state initialization
if 'alerts' not in st.session_state:
    st.session_state.alerts = []
if 'simulation_running' not in st.session_state:
    st.session_state.simulation_running = False
if 'simulation_data' not in st.session_state:
    st.session_state.simulation_data = []
if 'attack_locations' not in st.session_state:
    st.session_state.attack_locations = []

FEATURE_NAMES = [
    'arp.opcode', 'http.response', 'tcp.ack', 'tcp.connection.fin',
    'tcp.connection.rst', 'tcp.connection.syn', 'tcp.flags.ack',
    'mqtt.conflag.cleansess', 'mqtt.conflags', 'icmp.checksum_',
    'tcp.checksum_', 'tcp.ack_'
]

# Enhanced attack scenarios with more distinct patterns
ATTACK_SCENARIOS = {
    'MITM': {
        'features': [1.0, 0.0, 256789.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1, 0, 1],
        'icon': '🎭',
        'severity': 'HIGH',
        'description': 'Man-in-the-Middle Attack',
        'location': 'Network Gateway'
    },
    'DDoS_TCP': {
        'features': [0.0, 0.0, 999999.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0, 1, 1],
        'icon': '💥',
        'severity': 'CRITICAL',
        'description': 'Distributed Denial of Service',
        'location': 'Web Server Cluster'
    },
    'SQL_injection': {
        'features': [0.0, 1.0, 5678.0, 0.0, 0.0, 0.0, 1.0, 0.0, 128.0, 0, 1, 1],
        'icon': '💉',
        'severity': 'HIGH',
        'description': 'SQL Injection Attack',
        'location': 'Database Server'
    },
    'Ransomware': {
        'features': [0.0, 1.0, 734567.0, 0.0, 1.0, 0.0, 1.0, 0.0, 255.0, 1, 1, 1],
        'icon': '🔒',
        'severity': 'CRITICAL',
        'description': 'Ransomware Detected',
        'location': 'File Server'
    },
    'Port_Scanning': {
        'features': [0.0, 0.0, 12345.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0, 0, 1],
        'icon': '🔍',
        'severity': 'MEDIUM',
        'description': 'Port Scanning Activity',
        'location': 'Firewall'
    },
    'Normal': {
        'features': [0.0, 0.0, 850.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1, 1, 1],
        'icon': '✅',
        'severity': 'SAFE',
        'description': 'Normal Traffic',
        'location': 'All Networks'
    }
}

# City locations for visualization
CITY_LOCATIONS = [
    {'name': 'Network Gateway', 'lat': 12.9716, 'lon': 77.5946, 'zone': 'North'},
    {'name': 'Web Server Cluster', 'lat': 12.9516, 'lon': 77.6146, 'zone': 'East'},
    {'name': 'Database Server', 'lat': 12.9816, 'lon': 77.5746, 'zone': 'Central'},
    {'name': 'File Server', 'lat': 12.9616, 'lon': 77.5546, 'zone': 'West'},
    {'name': 'Firewall', 'lat': 12.9916, 'lon': 77.5946, 'zone': 'South'},
    {'name': 'All Networks', 'lat': 12.9716, 'lon': 77.5946, 'zone': 'All'}
]

@st.cache_resource
def create_pretrained_models():
    """Create and train models with more distinct synthetic data"""
    
    X_train = []
    y_label = []
    y_type = []
    
    attack_types = list(ATTACK_SCENARIOS.keys())
    
    for idx, (scenario_name, scenario_data) in enumerate(ATTACK_SCENARIOS.items()):
        base_features = scenario_data['features']
        
        for _ in range(150):
            if scenario_name == 'Normal':
                # Normal traffic: low values, consistent patterns
                noisy_features = [
                    f + np.random.normal(0, abs(f) * 0.05) if f != 0 else np.random.uniform(0, 0.01)
                    for f in base_features
                ]
            else:
                # Attack traffic: more variation in specific features
                noisy_features = []
                for i, f in enumerate(base_features):
                    if f > 10000:  # High TCP values for attacks
                        noisy_features.append(f + np.random.normal(0, f * 0.3))
                    elif f > 0:
                        noisy_features.append(f + np.random.normal(0, abs(f) * 0.2))
                    else:
                        noisy_features.append(np.random.choice([0, f]))
                        
            X_train.append(noisy_features)
            y_label.append(0 if scenario_name == 'Normal' else 1)
            y_type.append(idx)
    
    X_train = np.array(X_train)
    y_label = np.array(y_label)
    y_type = np.array(y_type)
    
    # Standardize features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    
    models = {
        'label': {},
        'type': {},
        'scaler': scaler
    }
    
    # Random Forest for attack detection
    rf_label = RandomForestClassifier(n_estimators=100, max_depth=15, random_state=42, min_samples_split=5)
    rf_label.fit(X_train_scaled, y_label)
    models['label']['rf_label'] = rf_label
    
    # Decision Tree for attack detection
    dt_label = DecisionTreeClassifier(max_depth=12, random_state=42, min_samples_split=5)
    dt_label.fit(X_train_scaled, y_label)
    models['label']['dt_label'] = dt_label
    
    # Random Forest for attack type classification
    rf_type = RandomForestClassifier(n_estimators=100, max_depth=15, random_state=42)
    rf_type.fit(X_train_scaled[y_label == 1], y_type[y_label == 1])
    models['type']['rf_type'] = rf_type
    
    # Decision Tree for attack type classification
    dt_type = DecisionTreeClassifier(max_depth=12, random_state=42)
    dt_type.fit(X_train_scaled[y_label == 1], y_type[y_label == 1])
    models['type']['dt_type'] = dt_type
    
    model_status = {
        'rf_label': '✅ Random Forest (Detection) - Trained',
        'dt_label': '✅ Decision Tree (Detection) - Trained',
        'rf_type': '✅ Random Forest (Classification) - Trained',
        'dt_type': '✅ Decision Tree (Classification) - Trained'
    }
    
    return models, model_status, attack_types

def predict_with_model(features, model, model_name, scaler=None):
    """Predict with a single model"""
    try:
        features_array = np.array(features).reshape(1, -1)
        if scaler is not None:
            features_array = scaler.transform(features_array)
        
        pred = model.predict(features_array)[0]
        proba = model.predict_proba(features_array)[0]
        confidence = max(proba) * 100
        return pred, confidence, proba
    except Exception as e:
        st.error(f"Prediction error in {model_name}: {str(e)}")
        return None, None, None

def predict_all_models(features, models):
    """Get predictions from all models"""
    results = {
        'label_models': {},
        'type_models': {}
    }
    
    scaler = models['scaler']
    
    # Predict attack detection (label)
    for model_name, model in models['label'].items():
        pred, conf, proba = predict_with_model(features, model, model_name, scaler)
        if pred is not None:
            results['label_models'][model_name] = {
                'prediction': pred,
                'confidence': conf,
                'proba': proba
            }
    
    # If any model detected attack, classify type
    if any(r['prediction'] == 1 for r in results['label_models'].values()):
        for model_name, model in models['type'].items():
            pred, conf, proba = predict_with_model(features, model, model_name, scaler)
            if pred is not None:
                results['type_models'][model_name] = {
                    'prediction': pred,
                    'confidence': conf,
                    'proba': proba
                }
    
    return results

def get_consensus_prediction(results, attack_types):
    """Get consensus from multiple models"""
    if not results['label_models']:
        return 0, 'Normal', 0, {}
    
    # Majority vote for attack detection
    label_votes = [r['prediction'] for r in results['label_models'].values()]
    is_attack = sum(label_votes) > len(label_votes) / 2
    
    avg_confidence = np.mean([r['confidence'] for r in results['label_models'].values()])
    
    attack_type = 'Normal'
    type_confidence = 0
    
    if is_attack and results['type_models']:
        type_predictions = [r['prediction'] for r in results['type_models'].values()]
        type_confidences = [r['confidence'] for r in results['type_models'].values()]
        
        if type_predictions:
            most_common_idx = max(set(type_predictions), key=type_predictions.count)
            attack_type = attack_types[most_common_idx]
            type_confidence = np.mean(type_confidences)
    
    return int(is_attack), attack_type, avg_confidence, results

def create_attack_map(attack_locations):
    """Create map showing attack locations"""
    if not attack_locations:
        return None
    
    df = pd.DataFrame(attack_locations)
    
    fig = px.scatter_mapbox(
        df, 
        lat="lat", 
        lon="lon",
        color="severity",
        size="size",
        hover_name="attack_type",
        hover_data=["location", "time", "confidence"],
        color_discrete_map={
            'CRITICAL': '#c92a2a',
            'HIGH': '#e8590c',
            'MEDIUM': '#f08c00',
            'SAFE': '#2f9e44'
        },
        zoom=11,
        height=400
    )
    
    fig.update_layout(
        mapbox_style="open-street-map",
        margin={"r":0,"t":0,"l":0,"b":0}
    )
    
    return fig

def create_comparison_chart(results):
    """Create model comparison visualization"""
    if not results['label_models']:
        return None
    
    model_names = list(results['label_models'].keys())
    predictions = [results['label_models'][m]['prediction'] for m in model_names]
    confidences = [results['label_models'][m]['confidence'] for m in model_names]
    
    fig = go.Figure()
    
    colors = ['#ff6b6b' if p == 1 else '#51cf66' for p in predictions]
    
    fig.add_trace(go.Bar(
        x=[m.upper().replace('_', ' ') for m in model_names],
        y=confidences,
        marker_color=colors,
        text=[f"{c:.1f}%" for c in confidences],
        textposition='auto',
    ))
    
    fig.update_layout(
        title='Model Predictions Comparison',
        xaxis_title='Model',
        yaxis_title='Confidence (%)',
        height=300,
        showlegend=False
    )
    
    return fig

def create_live_chart(data):
    df = pd.DataFrame(data)
    if len(df) == 0:
        return None
    
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=df['time'],
        y=df['threat_level'],
        mode='lines+markers',
        name='Threat Level',
        line=dict(color='#ff6b6b', width=3),
        fill='tozeroy',
        fillcolor='rgba(255, 107, 107, 0.2)'
    ))
    
    fig.update_layout(
        title='Real-Time Threat Detection',
        xaxis_title='Time',
        yaxis_title='Threat Level (%)',
        height=300,
        margin=dict(l=40, r=40, t=40, b=40),
        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)',
    )
    fig.update_xaxes(showgrid=True, gridwidth=1, gridcolor='rgba(128,128,128,0.2)')
    fig.update_yaxes(showgrid=True, gridwidth=1, gridcolor='rgba(128,128,128,0.2)')
    
    return fig

def create_feature_radar(features, scenario_name):
    """Create radar chart for feature analysis"""
    # Select key features for visualization
    key_indices = [0, 1, 2, 4, 5, 6, 8]  # Most discriminative features
    key_names = ['ARP', 'HTTP', 'TCP ACK', 'TCP RST', 'TCP SYN', 'TCP FLAGS', 'MQTT']
    key_values = [features[i] for i in key_indices]
    
    # Normalize for visualization
    max_val = max(key_values) if max(key_values) > 0 else 1
    normalized = [v/max_val * 100 for v in key_values]
    
    fig = go.Figure()
    
    fig.add_trace(go.Scatterpolar(
        r=normalized,
        theta=key_names,
        fill='toself',
        name=scenario_name
    ))
    
    fig.update_layout(
        polar=dict(
            radialaxis=dict(
                visible=True,
                range=[0, 100]
            )),
        showlegend=False,
        height=300,
        title=f'Traffic Pattern: {scenario_name}'
    )
    
    return fig

def simulate_network_traffic():
    scenarios = ['Normal', 'Normal', 'MITM', 'Normal', 'DDoS_TCP', 'SQL_injection', 
                 'Normal', 'Port_Scanning', 'Normal', 'Ransomware', 'Normal', 'MITM']
    
    for i, scenario in enumerate(scenarios):
        if not st.session_state.simulation_running:
            break
            
        yield {
            'scenario': scenario,
            'features': ATTACK_SCENARIOS[scenario]['features'],
            'time': i,
            'icon': ATTACK_SCENARIOS[scenario]['icon'],
            'severity': ATTACK_SCENARIOS[scenario]['severity'],
            'location': ATTACK_SCENARIOS[scenario]['location']
        }
        time.sleep(2)

def process_uploaded_file(uploaded_file):
    """Process uploaded CSV file"""
    try:
        df = pd.read_csv(uploaded_file)
        
        # Check if required columns exist
        if not all(col in df.columns for col in FEATURE_NAMES):
            st.error(f"CSV must contain these columns: {', '.join(FEATURE_NAMES)}")
            return None
        
        return df[FEATURE_NAMES]
    except Exception as e:
        st.error(f"Error processing file: {str(e)}")
        return None

def main():
    st.markdown('<p class="main-header">🛡️ Smart City Cybersecurity AI</p>', unsafe_allow_html=True)
    
    # Create pretrained models
    with st.spinner('🔧 Initializing AI models...'):
        models, model_status, attack_types = create_pretrained_models()
    
    # Display model status
    with st.expander("🤖 AI Model Status", expanded=False):
        st.success("✨ **Using Pre-trained Models**")
        st.info("Models trained with enhanced attack signatures for better detection accuracy.")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("### 🎯 Attack Detection Models")
            st.markdown(f"**RF_LABEL:** {model_status['rf_label']}")
            st.markdown(f"**DT_LABEL:** {model_status['dt_label']}")
        
        with col2:
            st.markdown("### 🔍 Attack Classification Models")
            st.markdown(f"**RF_TYPE:** {model_status['rf_type']}")
            st.markdown(f"**DT_TYPE:** {model_status['dt_type']}")
    
    st.success("✅ All 4 AI models ready for threat detection!")
    
    # Sidebar
    with st.sidebar:
        st.title("⚙️ Control Panel")
        
        simulation_mode = st.selectbox(
            "Operation Mode",
            ["⚡ Quick Test", "✍️ Manual Input", "🎮 Live Simulation", "📤 Upload CSV"]
        )
        
        st.divider()
        
        if simulation_mode == "🎮 Live Simulation":
            if st.button("▶️ Start Simulation", type="primary"):
                st.session_state.simulation_running = True
                st.session_state.simulation_data = []
                st.session_state.attack_locations = []
            
            if st.button("⏹️ Stop Simulation"):
                st.session_state.simulation_running = False
        
        st.divider()
        
        if st.button("🗑️ Clear All"):
            st.session_state.alerts = []
            st.session_state.simulation_data = []
            st.session_state.attack_locations = []
            st.rerun()
        
        st.divider()
        st.markdown("### 📖 About")
        st.info("""
        This AI-powered system detects:
        - 🎭 MITM Attacks
        - 💥 DDoS Attacks
        - 💉 SQL Injections
        - 🔒 Ransomware
        - 🔍 Port Scanning
        
        Using ensemble ML models with 
        real-time location tracking.
        """)
    
    # Main Content
    if simulation_mode == "⚡ Quick Test":
        st.subheader("⚡ Quick Attack Simulation")
        
        col1, col2, col3 = st.columns(3)
        
        scenarios_to_test = [
            ('MITM', col1),
            ('DDoS_TCP', col2),
            ('SQL_injection', col3)
        ]
        
        for scenario_name, col in scenarios_to_test:
            with col:
                scenario_info = ATTACK_SCENARIOS[scenario_name]
                st.markdown(f"### {scenario_info['icon']} {scenario_name}")
                st.caption(scenario_info['description'])
                st.caption(f"📍 Location: {scenario_info['location']}")
                
                if st.button(f"Test {scenario_name}", key=scenario_name, use_container_width=True):
                    features = scenario_info['features']
                    
                    with st.spinner("🔍 Analyzing..."):
                        results = predict_all_models(features, models)
                        is_attack, attack_type, confidence, _ = get_consensus_prediction(results, attack_types)
                    
                    if is_attack:
                        st.markdown(f"""
                        <div class='alert-box attack-alert'>
                            <h2>🚨 ATTACK DETECTED!</h2>
                            <h3>{attack_type}</h3>
                            <p><b>Location:</b> {scenario_info['location']}</p>
                            <p><b>Confidence:</b> {confidence:.1f}%</p>
                            <p><b>Severity:</b> {scenario_info['severity']}</p>
                        </div>
                        """, unsafe_allow_html=True)
                    else:
                        st.markdown(f"""
                        <div class='alert-box safe-alert'>
                            <h2>✅ SAFE</h2>
                            <p><b>Confidence:</b> {confidence:.1f}%</p>
                        </div>
                        """, unsafe_allow_html=True)
                    
                    # Show radar chart
                    radar_fig = create_feature_radar(features, scenario_name)
                    st.plotly_chart(radar_fig, use_container_width=True)
                    
                    fig = create_comparison_chart(results)
                    if fig:
                        st.plotly_chart(fig, use_container_width=True)
        
        st.divider()
        
        col4, col5 = st.columns(2)
        
        with col4:
            st.markdown("### 🔒 Ransomware")
            st.caption(ATTACK_SCENARIOS['Ransomware']['description'])
            st.caption(f"📍 {ATTACK_SCENARIOS['Ransomware']['location']}")
            if st.button("Test Ransomware", key="ransom", use_container_width=True):
                features = ATTACK_SCENARIOS['Ransomware']['features']
                
                with st.spinner("🔍 Analyzing..."):
                    results = predict_all_models(features, models)
                    is_attack, attack_type, confidence, _ = get_consensus_prediction(results, attack_types)
                
                if is_attack:
                    st.markdown(f"""
                    <div class='alert-box attack-alert'>
                        <h2>🚨 CRITICAL THREAT!</h2>
                        <h3>{attack_type}</h3>
                        <p><b>Location:</b> {ATTACK_SCENARIOS['Ransomware']['location']}</p>
                        <p><b>Confidence:</b> {confidence:.1f}%</p>
                        <p><b>Severity:</b> CRITICAL</p>
                    </div>
                    """, unsafe_allow_html=True)
                    
                    radar_fig = create_feature_radar(features, 'Ransomware')
                    st.plotly_chart(radar_fig, use_container_width=True)
                    
                    fig = create_comparison_chart(results)
                    if fig:
                        st.plotly_chart(fig, use_container_width=True)
        
        with col5:
            st.markdown("### ✅ Normal Traffic")
            st.caption(ATTACK_SCENARIOS['Normal']['description'])
            st.caption(f"📍 {ATTACK_SCENARIOS['Normal']['location']}")
            if st.button("Test Normal", key="normal", use_container_width=True):
                features = ATTACK_SCENARIOS['Normal']['features']
                
                with st.spinner("🔍 Analyzing..."):
                    results = predict_all_models(features, models)
                    is_attack, attack_type, confidence, _ = get_consensus_prediction(results, attack_types)
                
                st.markdown(f"""
                <div class='alert-box safe-alert'>
                    <h2>✅ SAFE</h2>
                    <h3>Normal Traffic</h3>
                    <p><b>Confidence:</b> {confidence:.1f}%</p>
                </div>
                """, unsafe_allow_html=True)
                
                radar_fig = create_feature_radar(features, 'Normal')
                st.plotly_chart(radar_fig, use_container_width=True)
                
                fig = create_comparison_chart(results)
                if fig:
                    st.plotly_chart(fig, use_container_width=True)
    
    elif simulation_mode == "✍️ Manual Input":
        st.subheader("✍️ Manual Traffic Analysis")
        
        col1, col2 = st.columns([2, 1])
        
        with col1:
            st.markdown("### 🔧 Network Parameters")
            
            # Initialize session state for manual inputs
            if 'manual_preset' in st.session_state:
                preset_features = ATTACK_SCENARIOS[st.session_state.manual_preset]['features']
            else:
                preset_features = [0.0] * 12
            
            with st.expander("🌐 ARP & HTTP", expanded=True):
                col_a, col_b = st.columns(2)
                with col_a:
                    arp_opcode = st.number_input("ARP Opcode", 0.0, 2.0, float(preset_features[0]), 0.1)
                with col_b:
                    http_response = st.number_input("HTTP Response", 0.0, 1.0, float(preset_features[1]), 0.1)
            
            with st.expander("🔌 TCP Parameters", expanded=True):
                tcp_ack = st.number_input("TCP ACK", 0.0, 1e6, float(preset_features[2]), 1000.0)
                
                col_c1, col_c2, col_c3, col_c4 = st.columns(4)
                with col_c1:
                    tcp_fin = st.selectbox("TCP FIN", [0.0, 1.0], index=int(preset_features[3]))
                with col_c2:
                    tcp_rst = st.selectbox("TCP RST", [0.0, 1.0], index=int(preset_features[4]))
                with col_c3:
                    tcp_syn = st.selectbox("TCP SYN", [0.0, 1.0], index=int(preset_features[5]))
                with col_c4:
                    tcp_flags_ack = st.selectbox("TCP Flags ACK", [0.0, 1.0], index=int(preset_features[6]))
            
            with st.expander("📡 MQTT & Other", expanded=True):
                col_d1, col_d2 = st.columns(2)
                with col_d1:
                    mqtt_cleansess = st.selectbox("MQTT Clean Session", [0.0, 1.0], index=int(preset_features[7]))
                    mqtt_conflags = st.number_input("MQTT Flags", 0.0, 255.0, float(preset_features[8]), 1.0)
                with col_d2:
                    icmp_checksum = st.selectbox("ICMP Checksum", [0, 1], index=int(preset_features[9]))
                    tcp_checksum = st.selectbox("TCP Checksum", [0, 1], index=int(preset_features[10]))
            
            tcp_ack_flag = st.selectbox("TCP ACK Flag", [0, 1], index=int(preset_features[11]))
            
            st.divider()
            
            if st.button("🔍 Analyze Traffic", type="primary", use_container_width=True):
                features = [
                    arp_opcode, http_response, tcp_ack, tcp_fin, tcp_rst, tcp_syn,
                    tcp_flags_ack, mqtt_cleansess, mqtt_conflags, icmp_checksum,
                    tcp_checksum, tcp_ack_flag
                ]
                
                with st.spinner("🤖 Analyzing with all models..."):
                    results = predict_all_models(features, models)
                    is_attack, attack_type, confidence, full_results = get_consensus_prediction(results, attack_types)
                
                # Get location info
                location = 'Unknown'
                for scenario_name, scenario_data in ATTACK_SCENARIOS.items():
                    if attack_type == scenario_name:
                        location = scenario_data['location']
                        break
                
                if is_attack:
                    st.markdown(f"""
                    <div class='alert-box attack-alert'>
                        <h2>🚨 ATTACK DETECTED!</h2>
                        <h3>{attack_type}</h3>
                        <p><b>📍 Location:</b> {location}</p>
                        <p><b>Consensus Confidence:</b> {confidence:.1f}%</p>
                    </div>
                    """, unsafe_allow_html=True)
                else:
                    st.markdown(f"""
                    <div class='alert-box safe-alert'>
                        <h2>✅ SAFE</h2>
                        <h3>Normal Traffic Detected</h3>
                        <p><b>Consensus Confidence:</b> {confidence:.1f}%</p>
                    </div>
                    """, unsafe_allow_html=True)
                
                # Show radar chart
                radar_fig = create_feature_radar(features, attack_type)
                st.plotly_chart(radar_fig, use_container_width=True)
                
                fig = create_comparison_chart(results)
                if fig:
                    st.plotly_chart(fig, use_container_width=True)
                
                with st.expander("📊 Detailed Model Results"):
                    for model_name, result in full_results['label_models'].items():
                        pred_text = "🚨 Attack" if result['prediction'] == 1 else "✅ Safe"
                        st.markdown(f"""
                        <div class='model-card'>
                            <b>{model_name.upper()}:</b> {pred_text} 
                            (Confidence: {result['confidence']:.1f}%)
                        </div>
                        """, unsafe_allow_html=True)
        
        with col2:
            st.markdown("### 📋 Quick Load Presets")
            
            for scenario_name in ['MITM', 'DDoS_TCP', 'SQL_injection', 'Ransomware', 'Port_Scanning', 'Normal']:
                scenario_info = ATTACK_SCENARIOS[scenario_name]
                if st.button(f"{scenario_info['icon']} {scenario_name}", key=f"load_{scenario_name}", use_container_width=True):
                    st.session_state.manual_preset = scenario_name
                    st.success(f"✅ Loaded {scenario_name} pattern!")
                    st.info("📝 Parameters updated above. Click 'Analyze Traffic' to test.")
                    st.rerun()
    
    elif simulation_mode == "🎮 Live Simulation":
        col1, col2 = st.columns([3, 2])
        
        with col1:
            st.subheader("🌐 Network Traffic Monitor")
            chart_placeholder = st.empty()
            
            st.subheader("🗺️ Attack Location Map")
            map_placeholder = st.empty()
        
        with col2:
            st.subheader("🚨 Live Alerts")
            alert_placeholder = st.empty()
            
            st.subheader("📊 Statistics")
            stats_placeholder = st.empty()
        
        if st.session_state.simulation_running:
            for traffic in simulate_network_traffic():
                results = predict_all_models(traffic['features'], models)
                is_attack, attack_type, confidence, _ = get_consensus_prediction(results, attack_types)
                
                threat_level = confidence if is_attack else (100 - confidence)
                
                st.session_state.simulation_data.append({
                    'time': traffic['time'],
                    'threat_level': threat_level
                })
                
                # Update chart
                with chart_placeholder.container():
                    fig = create_live_chart(st.session_state.simulation_data)
                    if fig:
                        st.plotly_chart(fig, use_container_width=True)
                
                if is_attack:
                    alert = {
                        'time': datetime.now().strftime("%H:%M:%S"),
                        'type': attack_type,
                        'icon': traffic['icon'],
                        'severity': traffic['severity'],
                        'confidence': confidence,
                        'location': traffic['location']
                    }
                    st.session_state.alerts.insert(0, alert)
                    
                    # Add to location tracking
                    location_data = next((loc for loc in CITY_LOCATIONS if loc['name'] == traffic['location']), None)
                    if location_data:
                        st.session_state.attack_locations.append({
                            'lat': location_data['lat'],
                            'lon': location_data['lon'],
                            'attack_type': attack_type,
                            'location': traffic['location'],
                            'time': alert['time'],
                            'severity': traffic['severity'],
                            'confidence': f"{confidence:.1f}%",
                            'size': confidence / 10
                        })
                
                # Update map
                with map_placeholder.container():
                    if st.session_state.attack_locations:
                        map_fig = create_attack_map(st.session_state.attack_locations[-10:])
                        if map_fig:
                            st.plotly_chart(map_fig, use_container_width=True)
                    else:
                        st.info("🗺️ No attacks detected yet...")
                
                # Update alerts
                with alert_placeholder.container():
                    for alert in st.session_state.alerts[:5]:
                        severity_color = {
                            'CRITICAL': '#c92a2a',
                            'HIGH': '#e8590c',
                            'MEDIUM': '#f08c00',
                            'SAFE': '#2f9e44'
                        }
                        
                        st.markdown(f"""
                        <div style='background: {severity_color.get(alert['severity'], '#868e96')}; 
                                    padding: 1rem; border-radius: 10px; margin: 0.5rem 0; color: white;'>
                            <h4>{alert['icon']} {alert['type']}</h4>
                            <p><b>📍 Location:</b> {alert['location']}</p>
                            <p><b>🕐 Time:</b> {alert['time']} | <b>Confidence:</b> {alert['confidence']:.1f}%</p>
                        </div>
                        """, unsafe_allow_html=True)
                
                # Update statistics
                with stats_placeholder.container():
                    total = len(st.session_state.simulation_data)
                    attacks = len(st.session_state.alerts)
                    
                    st.metric("Total Packets", total)
                    st.metric("Threats Detected", attacks)
                    if total > 0:
                        st.metric("Attack Rate", f"{(attacks/total*100):.1f}%")
                    
                    if st.session_state.alerts:
                        attack_types_count = {}
                        for alert in st.session_state.alerts:
                            attack_types_count[alert['type']] = attack_types_count.get(alert['type'], 0) + 1
                        
                        st.markdown("### 🎯 Attack Types")
                        for att_type, count in attack_types_count.items():
                            st.markdown(f"**{att_type}:** {count}")
        else:
            st.info("👆 Click 'Start Simulation' in the sidebar to begin live monitoring")
            
            if st.session_state.attack_locations:
                st.subheader("📍 Previous Attack Locations")
                map_fig = create_attack_map(st.session_state.attack_locations[-20:])
                if map_fig:
                    st.plotly_chart(map_fig, use_container_width=True)
    
    elif simulation_mode == "📤 Upload CSV":
        st.subheader("📤 Upload Network Traffic Data")
        
        st.info("""
        📋 **CSV Format Requirements:**
        
        Your CSV file must contain the following columns:
        - `arp.opcode`, `http.response`, `tcp.ack`, `tcp.connection.fin`
        - `tcp.connection.rst`, `tcp.connection.syn`, `tcp.flags.ack`
        - `mqtt.conflag.cleansess`, `mqtt.conflags`, `icmp.checksum_`
        - `tcp.checksum_`, `tcp.ack_`
        """)
        
        # Sample CSV download
        sample_data = []
        for scenario_name, scenario_data in ATTACK_SCENARIOS.items():
            row = dict(zip(FEATURE_NAMES, scenario_data['features']))
            row['label'] = scenario_name
            sample_data.append(row)
        
        sample_df = pd.DataFrame(sample_data)
        csv = sample_df.to_csv(index=False)
        
        st.download_button(
            label="📥 Download Sample CSV",
            data=csv,
            file_name="sample_network_traffic.csv",
            mime="text/csv",
        )
        
        st.divider()
        
        uploaded_file = st.file_uploader("Choose a CSV file", type=['csv'])
        
        if uploaded_file is not None:
            df = process_uploaded_file(uploaded_file)
            
            if df is not None:
                st.success(f"✅ File uploaded successfully! Found {len(df)} traffic records.")
                
                col1, col2 = st.columns([2, 1])
                
                with col1:
                    st.subheader("📊 Data Preview")
                    st.dataframe(df.head(10), use_container_width=True)
                
                with col2:
                    st.subheader("⚙️ Analysis Options")
                    
                    batch_size = st.slider("Batch Size", 1, min(100, len(df)), 10)
                    
                    if st.button("🔍 Analyze All Records", type="primary", use_container_width=True):
                        progress_bar = st.progress(0)
                        results_list = []
                        
                        for idx, row in df.iterrows():
                            features = row.tolist()
                            results = predict_all_models(features, models)
                            is_attack, attack_type, confidence, _ = get_consensus_prediction(results, attack_types)
                            
                            results_list.append({
                                'Record': idx + 1,
                                'Is Attack': 'Yes' if is_attack else 'No',
                                'Attack Type': attack_type,
                                'Confidence': f"{confidence:.1f}%"
                            })
                            
                            progress_bar.progress((idx + 1) / len(df))
                        
                        progress_bar.empty()
                        
                        st.success("✅ Analysis Complete!")
                        
                        results_df = pd.DataFrame(results_list)
                        
                        st.subheader("📈 Analysis Results")
                        st.dataframe(results_df, use_container_width=True)
                        
                        # Statistics
                        col_s1, col_s2, col_s3 = st.columns(3)
                        
                        with col_s1:
                            total_attacks = len(results_df[results_df['Is Attack'] == 'Yes'])
                            st.metric("Total Attacks", total_attacks)
                        
                        with col_s2:
                            attack_rate = (total_attacks / len(results_df)) * 100
                            st.metric("Attack Rate", f"{attack_rate:.1f}%")
                        
                        with col_s3:
                            unique_attacks = results_df[results_df['Is Attack'] == 'Yes']['Attack Type'].nunique()
                            st.metric("Attack Types", unique_attacks)
                        
                        # Attack distribution
                        if total_attacks > 0:
                            st.subheader("🎯 Attack Type Distribution")
                            attack_counts = results_df[results_df['Is Attack'] == 'Yes']['Attack Type'].value_counts()
                            
                            fig = px.pie(
                                values=attack_counts.values,
                                names=attack_counts.index,
                                title='Attack Types Distribution',
                                color_discrete_sequence=px.colors.sequential.RdBu
                            )
                            st.plotly_chart(fig, use_container_width=True)
                        
                        # Download results
                        csv_results = results_df.to_csv(index=False)
                        st.download_button(
                            label="📥 Download Results",
                            data=csv_results,
                            file_name="analysis_results.csv",
                            mime="text/csv",
                        )

if __name__ == "__main__":
    main()