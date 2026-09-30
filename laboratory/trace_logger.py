import html

class TraceLogger:
    def __init__(self, filename="trace_log.html"):
        self.filename = filename
        self.records = []

    def log_interaction(self, architecture: str, event_payload: str, prompt: str, response: str, latency: float):
        self.records.append({
            "architecture": architecture,
            "event_payload": event_payload,
            "prompt": prompt,
            "response": response,
            "latency": latency
        })

    def save_html(self):
        html_content = """
        <!DOCTYPE html>
        <html lang="en">
        <head>
            <meta charset="UTF-8">
            <meta name="viewport" content="width=device-width, initial-scale=1.0">
            <title>OpenEDA - End-to-End Execution Trace</title>
            <style>
                body { font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif; margin: 20px; background-color: #f4f6f9; color: #333; }
                h1 { color: #2c3e50; text-align: center; }
                .record { background: #ffffff; padding: 20px; margin-bottom: 30px; border-radius: 8px; box-shadow: 0 4px 6px rgba(0,0,0,0.1); border-left: 5px solid #3498db; }
                .architecture { font-weight: bold; color: #2c3e50; font-size: 1.3em; margin-bottom: 10px; border-bottom: 1px solid #eaeaea; padding-bottom: 10px; }
                .latency { color: #e74c3c; font-weight: bold; font-size: 0.9em; float: right; }
                .section { margin-top: 15px; }
                .label { font-weight: bold; color: #7f8c8d; text-transform: uppercase; font-size: 0.85em; letter-spacing: 1px; }
                pre { background: #272822; color: #f8f8f2; padding: 15px; border-radius: 6px; overflow-x: auto; white-space: pre-wrap; font-family: 'Courier New', Courier, monospace; font-size: 0.95em; line-height: 1.4; }
                .payload pre { background: #e8f4fd; color: #2980b9; border: 1px solid #bce8f1; }
            </style>
        </head>
        <body>
            <h1>Execution Trace Timeline</h1>
            <p style="text-align: center; color: #7f8c8d;">End-to-End logs from Raw Event to Model Response</p>
        """
        for r in self.records:
            html_content += f"""
            <div class="record">
                <div class="architecture">Architecture: {html.escape(r['architecture'])} <span class="latency">Latency: {r['latency']:.2f}s</span></div>
                <div class="section payload"><span class="label">1. Raw Event Payload</span><pre>{html.escape(r['event_payload'])}</pre></div>
                <div class="section"><span class="label">2. Generated Prompt / Context</span><pre>{html.escape(r['prompt'])}</pre></div>
                <div class="section"><span class="label">3. LLM Response / Reasoning</span><pre>{html.escape(r['response'])}</pre></div>
            </div>
            """
        html_content += "</body></html>"
        with open(self.filename, 'w') as f:
            f.write(html_content)
