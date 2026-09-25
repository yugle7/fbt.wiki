import asyncio
import httpx
from typing import List

LLM_PROXY_API_TOKEN = "..." # Лучше брать из переменных окружения
LLM_PROXY_URL = "https://llm-proxy.t-tech.team"
# Попробуй модель без тяжелого ризонинга, если light всё ещё медленная
MODEL_NAME = "tgpt/qwen3-235b-a22b-instruct-2507" 
MAX_CONCURRENT_REQUESTS = 50 # Ограничитель параллелизма

async def get_model_response_async(
    client: httpx.AsyncClient,
    common_prefix: str,
    unique_suffix: str,
    semaphore: asyncio.Semaphore,
    max_tokens: int = 512 # Уменьшено для скорости
) -> str:
    async with semaphore:
        full_prompt = f"{common_prefix}\n{unique_suffix}"
        try:
            resp = await client.post(
                "/chat/completions",
                json={
                    "model": MODEL_NAME,
                    "messages": [{"role": "user", "content": full_prompt}],
                    "max_tokens": max_tokens,
                    # Если модель поддерживает, можно добавить параметры для отключения ризонинга
                    # "extra_body": {"chat_template_kwargs": {"preserve_thinking": False}} 
                },
                timeout=30.0
            )
            resp.raise_for_status()
            data = resp.json()
            return data["choices"][0]["message"]["content"]
        except Exception as e:
            return f"Error: {str(e)}"

async def main():
    common_part = "Ты опытный аналитик. Проанализируй следующие данные и дай краткий вывод."
    unique_parts = [f"Данные набора {i}: ..." for i in range(100)] # Твои уникальные запросы

    # Создаем один клиент на все запросы
    async with httpx.AsyncClient(
        base_url=LLM_PROXY_URL,
        headers={
            "Authorization": f"Bearer {LLM_PROXY_API_TOKEN}",
            "Content-Type": "application/json"
        },
        timeout=httpx.Timeout(30.0, connect=5.0)
    ) as client:
        
        semaphore = asyncio.Semaphore(MAX_CONCURRENT_REQUESTS)
        
        tasks = [
            get_model_response_async(client, common_part, suffix, semaphore)
            for suffix in unique_parts
        ]
        
        # Запускаем все задачи конкурентно, но ограничено семафором
        results = await asyncio.gather(*tasks)
        
        for res in results:
            print(res)

if __name__ == "__main__":
    asyncio.run(main())
