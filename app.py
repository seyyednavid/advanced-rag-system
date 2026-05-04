import gradio as gr
from dotenv import load_dotenv
from pathlib import Path

from pro_implementation.answer import answer_question
# from implementation.answer import answer_question

load_dotenv(override=True)


#  Clean file path to show each chunk belong to which document
def clean_source(path):
    try:
        p = Path(path)
        return f"{p.parts[-2]}/{p.name}"
    except:
        return path


#  Context UI (HTML safe)
def format_context(context):
    result = """<div style="
        background-color: white;
        padding: 20px;
        border-radius: 12px;
        border: 1px solid #eee;
        height: 560px;
        overflow-y: auto;
    ">
    <h2 style='color: #ff7800; margin-bottom: 15px;'>
    📚 Retrieved Context
    </h2>
    """

    for doc in context:
        source = clean_source(doc.metadata.get("source", "Unknown"))

        result += f"""
        <div style="
            border: 1px solid #eee;
            border-radius: 10px;
            padding: 12px;
            margin-bottom: 12px;
            background-color: #fafafa;
        ">
            <div style="
                color:#ff7800;
                font-weight:600;
                margin-bottom:6px;
                font-size: 14px;
            ">
                📄 {source}
            </div>

            <div style="
                font-size: 14px;
                line-height:1.6;
                color: #333;
            ">
                {doc.page_content}
            </div>
        </div>
        """

    result += "</div>"
    return result


def chat(history):
    if not history:
        return history, ""

    last_message = history[-1]["content"]

    # convert dict → string
    if isinstance(last_message, dict):
        last_message = last_message.get("text", str(last_message))

    last_message = str(last_message)

    clean_history = [
        {
            "role": msg["role"],
            "content": (
                msg["content"].get("text")
                if isinstance(msg["content"], dict)
                else str(msg["content"])
            )
        }
        for msg in history[:-1]
        if isinstance(msg, dict) and msg.get("content") is not None
    ]

    answer, context = answer_question(last_message, clean_history)

    # 🔥 THIS is the correct place
    if isinstance(answer, list):
        if len(answer) > 0 and isinstance(answer[0], dict):
            answer = answer[0].get("text", str(answer[0]))

    elif isinstance(answer, dict):
        answer = answer.get("text", str(answer))

    answer = str(answer)

    return (
        history + [{"role": "assistant", "content": answer}],
        format_context(context)
    )




def main():
    
    def put_message_in_chatbot(message, history):
        return "", history + [{"role": "user", "content": message}]
    
    theme = gr.themes.Soft(
        font=["Inter", "system-ui", "sans-serif"],
        primary_hue="orange"
    )
    

    with gr.Blocks(
        title="Insurellm Assistant",
        theme=theme
    ) as ui:

        # ✅ Header
        gr.Markdown("""
<div style="text-align: center; margin-bottom: 30px;">
<h1 style="font-size: 40px; margin-bottom: 10px;">
🏢 Insurellm AI Assistant
</h1>
<p style="font-size: 18px; color: #666;">
Ask anything about <b>employees</b>, <b>contracts</b>, or <b>products</b>
</p>
</div>
""")

        with gr.Row():

            #  Chat
            with gr.Column(scale=1):

                chatbot = gr.Chatbot( value=[],
                    label="💬 Conversation",
                    height=600
                )

                message = gr.Textbox(
                    placeholder="Ask a question...",
                    show_label=False,
                    container=True
                )

            # 🔹 Context (IMPORTANT CHANGE → HTML)
            with gr.Column(scale=1):

                context_html = gr.HTML(
                    value="""
<div style="
    background-color: white;
    padding: 20px;
    border-radius: 12px;
    border: 1px solid #eee;
    height: 560px;
    display:flex;
    align-items:center;
    justify-content:center;
    color:#999;
">
    📚 Context will appear here
</div>
"""
                )

        # Interaction - Event Chain
        message.submit(
            put_message_in_chatbot,
            inputs=[message, chatbot],
            outputs=[message, chatbot]
        ).then(
            chat,
            inputs=chatbot,
            outputs=[chatbot, context_html]  
        )

    ui.launch(inbrowser=True, theme=theme)


if __name__ == "__main__":
    main()