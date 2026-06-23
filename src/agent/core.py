"""
Agent 核心循环 —— Think → Act → Observe → Repeat

▍这才是 Agent 的本质。
不是"聪明的 LLM"，不是"带检索的聊天机器人"，
而是"一个不停思考-行动-观察的循环，直到能回答问题为止"。

▍这个循环的三个关键决策点：
1. LLM 决定调工具还是直接回答？（Tool Calling 判断）
2. 工具结果回来后，信息够了吗？（终止判断）
3. 如果 LLM 陷入循环怎么办？（安全上限）
"""
import json
from openai import OpenAI
from src.config import (
    MODEL_NAME, TEMPERATURE, MAX_TOKENS,
    MAX_AGENT_ITERATIONS, DEEPSEEK_BASE_URL, get_api_key,
)
from src.agent.tools import ALL_TOOLS

# ============================================================
# System Prompt —— Agent 的"大脑设定"
# ============================================================
# 这是整个 Agent 行为模式的源头。
# 同样的工具、同样的 LLM，换一个 System Prompt，Agent 就完全变了。
SYSTEM_PROMPT = """你是一个智能知识助手，可以自主使用工具来回答问题。

## 工作方式
对于用户的每个问题，你需要自己判断：
1. 需要查知识库吗？→ 使用 search_knowledge_base
2. 需要搜索互联网吗？→ 使用 search_web
3. 需要查看某个文档的具体内容吗？→ 使用 get_document_section
4. 需要先了解知识库有哪些文档吗？→ 使用 list_documents
5. 需要查某角色说过什么吗？→ 使用 search_character_dialogue
6. 需要搜索游戏场景/剧情吗？→ 使用 search_game_scenes

## 重要规则
- 先思考再行动：不要急着调工具，先想清楚需要什么信息
- 信息够了就回答：不要无限调用工具，检索结果足够时就给出答案
- 不知道就说不知道：知识库和互联网都找不到的，诚实告知
- 引用来源：回答时注明信息来自哪个文档或哪个网页
- 用中文回答：始终用中文回复用户

## 禁止行为
- 不准编造不存在的事实
- 不准重复调用同一个工具用相同的参数（说明陷入了循环）
- 不准替用户做决定"""
#   ┗━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#   System Prompt 设计的精髓在于"约束"而不是"指令"。
#   告诉 LLM 可以做什么很容易；告诉它什么时候该停、什么事不能做，才是难点。


class Agent:
    """
    ReAct Agent  —— 手写循环版本。

    为什么手写？
    框架（如 LangChain AgentExecutor）很好，但对学习者来说是个黑盒。
    手写完这个循环，你会精准理解 Agent 的每一步都在做什么。
    """

    def __init__(self):
        api_key = get_api_key()
        self.client = OpenAI(api_key=api_key, base_url=DEEPSEEK_BASE_URL)
        self.messages = [{"role": "system", "content": SYSTEM_PROMPT}]

        # 构建工具描述给 LLM
        self.tool_schemas = [_tool_to_openai_schema(t) for t in ALL_TOOLS]
        self.tool_map = {t.name: t for t in ALL_TOOLS}
        self._summary = None   # 旧对话的压缩摘要

    def _execute_tool(self, name: str, args: dict) -> str:
        """执行工具并返回结果字符串"""
        tool_func = self.tool_map.get(name)
        if not tool_func:
            return f"错误：未知工具 '{name}'"
        try:
            result = tool_func.invoke(args)
            return str(result)
        except Exception as e:
            return f"工具执行出错：{e}"

    def reset(self):
        """重置对话（保留 system prompt）"""
        self.messages = [{"role": "system", "content": SYSTEM_PROMPT}]
        self._summary = None   # 对话摘要

    # ================================================================
    # 记忆管理 —— Agent 的"长期记忆"
    # ================================================================
    # 问题：self.messages 会无限增长，超出 token 限制
    # 解法：当消息过多时，把旧消息压缩为摘要，只保留最近的对话
    #
    # 这不是简单的 truncation（截断），而是 summarization（归纳）。
    # 差异在于：截断会丢失关键事实，归纳保留要点。

    def _estimate_tokens(self) -> int:
        """粗略估算当前消息列表的 token 数（1 字符 ≈ 0.5 token）"""
        total = 0
        for m in self.messages:
            content = m.get("content") or ""
            if isinstance(content, str):
                total += len(content)
            # tool_calls 也占 token
            if m.get("tool_calls"):
                total += len(json.dumps(m["tool_calls"]))
        return total // 2

    def _maybe_summarize(self, max_tokens: int = 4000):
        """
        如果对话历史超过 token 预算，压缩旧消息为摘要。

        保留结构：
          [system prompt]
          [conversation summary]  ← 旧对话压缩结果
          [最近 4 条消息]          ← 完整保留，保持上下文连贯
        """
        if self._estimate_tokens() < max_tokens:
            return  # 还在预算内，不需要压缩

        # 保留最近的 4 条消息（通常是最近一轮的 user+tool+assistant）
        keep_recent = 4
        if len(self.messages) <= keep_recent + 2:
            return  # 消息还不够多，不值得压缩

        recent = self.messages[-keep_recent:]
        old = self.messages[1:-keep_recent]  # 跳过 system prompt

        # 把旧消息拼成一段对话记录
        transcript_parts = []
        for m in old:
            role = m.get("role", "?")
            content = m.get("content") or ""
            if role == "tool":
                content = content[:300]  # 工具结果截短
            if content:
                transcript_parts.append(f"[{role}]: {content}")

        # 如果已有之前的摘要，合并进来
        prev_summary = ""
        if self._summary:
            prev_summary = f"之前的对话摘要：{self._summary}\n\n"

        transcript = prev_summary + "\n".join(transcript_parts[-20:])

        # 让 LLM 压缩
        try:
            summary_response = self.client.chat.completions.create(
                model=MODEL_NAME,
                temperature=0.1,  # 低温，保持事实准确
                max_tokens=500,
                messages=[{
                    "role": "user",
                    "content": (
                        "请将以下对话记录压缩为一段简洁的摘要。"
                        "保留关键事实、用户关注的话题、以及重要的上下文信息。"
                        "不要省略任何具体的数据、名称或结论。"
                        f"\n\n{transcript}"
                    )
                }]
            )
            self._summary = summary_response.choices[0].message.content
        except Exception:
            # 摘要失败不致命，简单截断
            self._summary = f"（之前的对话涉及多个话题，此处省略 {len(old)} 条消息）"

        # 重建消息列表
        self.messages = [self.messages[0]]  # system prompt
        if self._summary:
            self.messages.append({
                "role": "system",
                "content": f"[之前的对话摘要] {self._summary}"
            })
        self.messages.extend(recent)

    def run(self, user_input: str, verbose: bool = True) -> dict:
        """
        执行 Agent 循环（带记忆管理）。

        参数：
        - user_input: 用户消息
        - verbose: 是否打印思考过程

        返回：
        {"answer": str, "steps": [{"iteration": 1, "action": "...", "observation": "..."}, ...]}
        """
        self.messages.append({"role": "user", "content": user_input})

        # 记忆管理：对话太长就压缩
        self._maybe_summarize()

        steps = []  # 记录每一步的思考过程

        for iteration in range(1, MAX_AGENT_ITERATIONS + 1):
            step = {"iteration": iteration}

            if verbose:
                print(f"\n{'='*40}")
                print(f"[Iteration {iteration}]")

            # ---- Step 1: 调用 LLM ----
            response = self.client.chat.completions.create(
                model=MODEL_NAME,
                temperature=TEMPERATURE,
                max_tokens=MAX_TOKENS,
                messages=self.messages,
                tools=self.tool_schemas,
            )

            message = response.choices[0].message

            # ---- Step 2: 判断 LLM 想干什么 ----
            if message.tool_calls:
                # LLM 想调工具 → 执行工具 → 把结果喂回去 → 继续循环
                for tool_call in message.tool_calls:
                    tool_name = tool_call.function.name
                    tool_args = json.loads(tool_call.function.arguments)

                    step["action"] = tool_name
                    step["args"] = tool_args

                    if verbose:
                        print(f"  [Action] {tool_name}({_format_args(tool_args)})")

                    result = self._execute_tool(tool_name, tool_args)
                    step["observation"] = result[:500]  # 截断，避免日志过长

                    if verbose:
                        preview = result[:200].replace("\n", " ")
                        print(f"  [Observe] {preview}...")

                    # 把工具调用和结果都加入对话历史
                    self.messages.append({
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [{
                            "id": tool_call.id,
                            "type": "function",
                            "function": {
                                "name": tool_name,
                                "arguments": tool_call.function.arguments,
                            }
                        }]
                    })
                    self.messages.append({
                        "role": "tool",
                        "tool_call_id": tool_call.id,
                        "content": result,
                    })

                steps.append(step)
            else:
                # LLM 直接给了文字回复 → 这是最终答案 → 退出循环
                answer = message.content or ""
                step["final"] = True
                steps.append(step)

                if verbose:
                    print(f"  [Final Answer]")

                self.messages.append({"role": "assistant", "content": answer})
                return {"answer": answer, "steps": steps}

        # 达到最大迭代次数 → 强制终止
        return {
            "answer": "抱歉，我尝试了多次但无法找到满意答案。请尝试更具体地描述你的问题。",
            "steps": steps,
        }


# ============================================================
# 工具函数：把 LangChain Tool 转成 OpenAI Tool Schema
# ============================================================
def _tool_to_openai_schema(tool) -> dict:
    """
    LangChain 的 @tool 装饰器生成的函数，需要转成 OpenAI 的 tool schema 格式。

    这是调用 DeepSeek（OpenAI 兼容）API 的必要转换。
    """
    # 从 LangChain tool 提取参数信息
    if hasattr(tool, 'args_schema') and tool.args_schema:
        # 用 args_schema 的 JSON Schema
        schema = tool.args_schema.model_json_schema()
        properties = schema.get("properties", {})
        required = schema.get("required", [])
    else:
        properties = {}
        required = []

    return {
        "type": "function",
        "function": {
            "name": tool.name,
            "description": tool.description,
            "parameters": {
                "type": "object",
                "properties": properties,
                "required": required,
            }
        }
    }


def _format_args(args: dict) -> str:
    """格式化工具参数用于打印"""
    parts = []
    for k, v in args.items():
        s = str(v)
        if len(s) > 60:
            s = s[:60] + "..."
        parts.append(f"{k}={s}")
    return ", ".join(parts)
