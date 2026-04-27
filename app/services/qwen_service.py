from openai import OpenAI

from app.config import settings
from app.schemas import SearchResultItem


class QwenService:
    def __init__(self) -> None:
        self.client: OpenAI | None = None
        api_key = settings.qwen_api_key.get_secret_value() if settings.qwen_api_key else None
        if api_key:
            self.client = OpenAI(
                api_key=api_key,
                base_url=settings.qwen_base_url,
            )

    def answer(self, query: str, results: list[SearchResultItem]) -> str:
        if not self.client:
            raise ValueError("Qwen API key is not configured. Please set QWEN_API_KEY or DASHSCOPE_API_KEY.")
        if not results:
            return "没有检索到可用于回答的相关资料。"

        context = self._build_context(results)
        completion = self.client.chat.completions.create(
            model=settings.qwen_model_name,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "你是一个严谨的 RAG 问答助手。请只基于用户提供的参考资料回答问题；"
                        "如果资料不足以回答，请明确说明资料不足。回答要简洁、准确，并尽量标明依据来源。"
                    ),
                },
                {
                    "role": "user",
                    "content": f"问题：{query}\n\n参考资料：\n{context}\n\n请给出答案。",
                },
            ],
            temperature=settings.qwen_temperature,
        )
        return completion.choices[0].message.content or ""

    @staticmethod
    def _build_context(results: list[SearchResultItem]) -> str:
        context_items: list[str] = []
        for index, item in enumerate(results, start=1):
            context_items.append(
                "\n".join(
                    [
                        f"[{index}] source: {item.source}",
                        f"score: {item.score:.4f}",
                        item.text,
                    ]
                )
            )
        return "\n\n".join(context_items)
