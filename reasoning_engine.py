from aiml_core.fault_classifier import FaultDiagnosis

def generate_reasoning(state: dict) -> str:
    fd = state['fault_diagnosis'] # FaultDiagnosis object
    hi = state['health_index']
    r50, r10, r90 = state['rul_p50'], state['rul_p10'], state['rul_p90']
    
    if fd.fault_mode == "Nominal":
        return (
            f"Engine #{state['engine_id']:03d} | Cycle {state['cycle']} | "
            f"RUL: {r50} cycles ({r10}-{r90} band) | HI: {hi:.1f}% [healthy]. "
            f"System operating within normal parameters. No active component degradation detected."
        )
        
    pa = state['pma_attributions'] # {sensor: attribution_value}
    pct = lambda v: f"{abs(v)*100:.0f}%"
    direction = lambda v: 'above' if v > 0 else 'below'
    top_s = fd.primary_sensor
    top_v = pa.get(top_s, 0.0)
    sec_s = fd.secondary_sensor
    sec_v = pa.get(sec_s, 0.0)
    hi_status = 'critical' if hi < 40 else ('degraded' if hi < 70 else 'healthy')
    return (
        f"Engine #{state['engine_id']:03d} | Cycle {state['cycle']} | "
        f"RUL: {r50} cycles ({r10}-{r90} band) | HI: {hi:.1f}% [{hi_status}]. "
        f"Primary driver: {top_s} running {pct(top_v)} {direction(top_v)} healthy baseline "
        f"(attribution {top_v:+.2f}), with {sec_s} at {sec_v:+.2f}. "
        f"Fault mode: {fd.fault_mode} – {fd.explanation}. "
        f"Confidence: {fd.confidence*100:.0f}%. "
        f"Recommended: {fd.recommended_action}."
    )


def answer_reasoning_question(state: dict, question: str) -> str:
    """
    Analyzes the user's question and generates a highly relevant, context-specific
    response using the current digital twin engine state.
    """
    q = question.lower().strip()
    
    engine_id = state.get('engine_id', 0)
    cycle = state.get('cycle', 0)
    hi = state.get('health_index', 100.0)
    r50 = state.get('rul_p50', 150.0)
    r10 = state.get('rul_p10', 150.0)
    r90 = state.get('rul_p90', 150.0)
    fd = state.get('fault_diagnosis')
    pa = state.get('pma_attributions', {})
    sensors = state.get('sensors', {})
    
    # Helper to extract FaultDiagnosis properties whether it's an object or dict
    def get_fd_attr(attr, default="N/A"):
        if fd is None:
            return default
        if isinstance(fd, dict):
            return fd.get(attr, default)
        return getattr(fd, attr, default)
        
    fault_mode = get_fd_attr('fault_mode', 'Nominal')
    explanation = get_fd_attr('explanation', 'System operating within normal parameters')
    primary_sensor = get_fd_attr('primary_sensor', 'N/A')
    secondary_sensor = get_fd_attr('secondary_sensor', 'N/A')
    confidence = get_fd_attr('confidence', 1.0)
    recommended_action = get_fd_attr('recommended_action', 'Routine maintenance schedule')
    
    # 1. Health Index questions
    if any(k in q for k in ["health", "condition", "hi", "how is", "status", "degrad"]):
        if hi >= 70:
            status_desc = "HEALTHY"
            detail = "The LSTM Autoencoder reconstruction errors are well within normal limits, indicating no structural degradation."
        elif hi >= 40:
            status_desc = "DEGRADED"
            detail = f"Early-stage anomalies have been detected. The primary driver of this degradation is {primary_sensor}."
        else:
            status_desc = "CRITICAL"
            detail = f"Severe component degradation is active. The system is at high risk of failure. Immediate maintenance is advised."
            
        return (
            f"**Engine Health Status:**\n"
            f"Engine #{engine_id:03d} is currently in a **{status_desc}** state with a **Health Index of {hi:.1f}%** at cycle {cycle}.\n\n"
            f"{detail}\n"
            f"- Autoencoder Threshold: {state.get('ae_threshold', 0.1):.4f}\n"
            f"- Recommended Action: {recommended_action}"
        )
        
    # 2. Remaining Useful Life (RUL) questions
    if any(k in q for k in ["rul", "remaining useful", "fail", "life", "last", "cycles left", "when"]):
        return (
            f"**Remaining Useful Life (RUL) Prognosis:**\n"
            f"The Bayesian LSTM model predicts that Engine #{engine_id:03d} has **{r50:.1} cycles remaining**.\n\n"
            f"Due to the probabilistic nature of our MC Dropout inference, we have established the following uncertainty bounds:\n"
            f"- **P10 (Pessimistic):** {r10:.1} cycles remaining\n"
            f"- **P50 (Expected RUL):** {r50:.1} cycles\n"
            f"- **P90 (Optimistic):** {r90:.1} cycles\n"
            f"- **HI Uncertainty (Std Dev):** {state.get('hi_uncertainty', 0.0):.2f}\n\n"
            f"The probability of failure within the next 30 cycles is estimated at **{state.get('failure_prob', 0.0):.1f}%**."
        )
        
    # 3. Fault / Diagnosis questions
    if any(k in q for k in ["fault", "diagnosis", "issue", "wrong", "problem", "mode"]):
        if fault_mode == "Nominal":
            return (
                f"**Diagnostic Report:**\n"
                f"Engine #{engine_id:03d} is operating **Nominally**. There are no active faults or anomalous trends detected in the sensor telemetry."
            )
        else:
            return (
                f"**Diagnostic Report:**\n"
                f"A **{fault_mode}** fault has been diagnosed with **{confidence*100:.0f}% confidence**.\n\n"
                f"- **Explanation:** {explanation}\n"
                f"- **Primary Telemetry Driver:** {primary_sensor} (anomalous deviation)\n"
                f"- **Secondary Telemetry Driver:** {secondary_sensor}\n"
                f"- **Action Plan:** {recommended_action}"
            )
            
    # 4. Sensor / Attribution / Driver questions
    if any(k in q for k in ["sensor", "attribution", "driver", "shap", "pma", "signal", "value", "channel"]):
        driver_details = []
        for sensor, attr in sorted(pa.items(), key=lambda x: abs(x[1]), reverse=True)[:3]:
            raw_val = sensors.get(sensor, 0.0)
            driver_details.append(f"- **{sensor}**: Attribution: {attr:+.3f} | Current Value: {raw_val:.2f}")
            
        drivers_str = "\n".join(driver_details)
        return (
            f"**Telemetry & Feature Attribution Analysis:**\n"
            f"For Engine #{engine_id:03d} at cycle {cycle}, the top anomalous sensor drivers contributing to the diagnostic state are:\n\n"
            f"{drivers_str}\n\n"
            f"These attributions are computed in real-time using our **PMA (Predictive Maintenance Attribution) Explainer** based on Isolation Forest anomaly scores."
        )
        
    # 5. Action / Recommendation questions
    if any(k in q for k in ["action", "recommend", "fix", "maintenance", "do", "repair"]):
        return (
            f"**Recommended Maintenance Action:**\n"
            f"The recommended action for Engine #{engine_id:03d} is:\n"
            f"👉 **{recommended_action}**\n\n"
            f"This recommendation is based on the diagnosed **{fault_mode}** fault mode (Confidence: {confidence*100:.0f}%). "
            f"Executing this action will help prevent secondary degradation and extend the remaining useful life of the turbofan unit."
        )
        
    # 6. Greetings / Help
    if any(k in q for k in ["hello", "hi", "hey", "who are you", "assistant", "help", "chatbot"]):
        return (
            f"Hello! I am the **Aero-Twin AI Assistant**, your digital twin copilot.\n\n"
            f"I can help you analyze the telemetry, diagnostics, and prognostics of **Engine #{engine_id:03d}** at **Cycle {cycle}**.\n\n"
            f"You can ask me questions like:\n"
            f"1. *What is the current health index of the engine?*\n"
            f"2. *What is the predicted RUL and its uncertainty bounds?*\n"
            f"3. *What faults have been diagnosed?*\n"
            f"4. *Which sensors are the primary drivers of the anomaly?*\n"
            f"5. *What maintenance actions are recommended?*"
        )
        
    # Fallback: Summary
    return (
        f"**Engine #{engine_id:03d} (Cycle {cycle}) Digital Twin Summary:**\n"
        f"- **Health Index:** {hi:.1f}% ({'Healthy' if hi >= 70 else 'Degraded' if hi >= 40 else 'Critical'})\n"
        f"- **Predicted RUL:** {r50} cycles (Confidence Band: {r10} - {r90} cycles)\n"
        f"- **Diagnosed Fault:** {fault_mode} (Confidence: {confidence*100:.0f}%)\n"
        f"- **Primary Driver:** {primary_sensor}\n"
        f"- **Recommended Action:** {recommended_action}\n\n"
        f"*Feel free to ask me more specific questions about the health, RUL, faults, or sensors of this engine!*"
    )
