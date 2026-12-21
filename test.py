import asyncio
import os

from dotenv import load_dotenv
from openai import AsyncOpenAI

load_dotenv()


async def get_registered_models(client: AsyncOpenAI) -> str:
    models_page = await client.models.list()
    model_ids = [model.id for model in models_page.data]
    print(f"Registered models: {model_ids}")
    model = model_ids[0] if model_ids else ""
    print(f"Selected model: {model}\n")
    return model


async def compl_endpoint(client: AsyncOpenAI, model: str) -> None:
    print("### Completion Endpoint ###")
    response = await client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": "Hello, how are you?"}],
        stream=True,
    )

    current_section = None
    async for chunk in response:
        delta = chunk.choices[0].delta
        for section, text in (
            ("Thinking", getattr(delta, "reasoning_content", None)),
            ("Answer", delta.content),
        ):
            if text:
                if section != current_section:
                    if current_section is not None:
                        print()
                    print(f"{section}: ", end="", flush=True)
                    current_section = section
                print(text, end="", flush=True)
    if current_section is not None:
        print("\n\n")


async def resp_endpoint(client: AsyncOpenAI, model: str) -> None:
    print("### Response Endpoint ###")
    response = await client.responses.create(
        model=model,
        input=[{"role": "user", "content": "Hello, how are you?"}],
        max_output_tokens=50,
    )
    print(response.output_text)


async def main() -> None:
    # Instantiate once at app startup (e.g., FastAPI lifespan)
    llm_client = AsyncOpenAI(
        base_url=os.getenv("CLIMATECLAW_VLLM_API_BASE") or "https://llm.dkrz.de/v1",
        api_key=os.getenv("CLIMATECLAW_LITE_LLM_API_KEY") or "sk-123456",
    )
    model = await get_registered_models(llm_client)
    await compl_endpoint(llm_client, model)
    await resp_endpoint(llm_client, model)


if __name__ == "__main__":
    asyncio.run(main())
