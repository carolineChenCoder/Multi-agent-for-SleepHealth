from typing import TypedDict,Annotated,List,Literal,Optional,Dict,Any
from langgraph.graph import StateGraph, END, START
from langchain.agents import AgentExecutor,create_tool_calling_agent
from langchain_core.messages import BaseMessage
from langchain_core.tools import tool
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import PydanticOutputParser
from langgraph.checkpoint.memory import MemorySaver

from langchain import hub
from operator import itemgetter
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate, HumanMessagePromptTemplate, SystemMessagePromptTemplate
from pydantic import BaseModel,Field
import json
import pandas as pd


# llm= ChatOpenAI(model_name="gpt-3.5-turbo", temperature=0)

import os
# os.environ["OPENAI_API_KEY"] = "sk-proj-xxxxx"
os.environ["DEEPSEEK_API_KEY"] = "xxxxx"

llm = ChatOpenAI(
    model="deepseek-chat",  # DeepSeek 的通用聊天模型
    openai_api_base="https://api.deepseek.com/v1",
    openai_api_key=os.environ.get("DEEPSEEK_API_KEY"),
    temperature=0.5
)

if os.environ.get("DEEPSEEK_API_KEY"):
    print("DeepSeek API Key 已加载。")
else:
    print("警告：DEEPSEEK_API_KEY 环境变量未设置！请检查您的环境配置。")


class SleepAnalysisState(TypedDict):
    sleep_data:dict
    metrics:dict
    report_draft:str
    alert_needed:bool
    user_feedback:str
    review_needed:bool

class SleepEvent(BaseModel):
    timestamp: str=Field(..., description="事件发生的时间戳")
    event_type: Literal["START_SLEEP", "WAKE_UP", "WAKE","DEEP_SLEEP","LIGHT_SLEEP","REM_SLEEP"]=Field(..., description="事件类型")
    duration_min: Optional[int]=Field(None, description="事件持续时间，单位为秒")
    
class CleanedSleepData(BaseModel):
    user_id:int
    date:str
    total_sleep_min:int=Field(..., description="总睡眠时间，单位为分钟")
    sleep_cycle_data:List[SleepEvent]=Field(..., description="睡眠周期事件列表")
    initial_wake_count: int=Field(..., description="初始醒来次数")

class AnalysisMetrics(BaseModel):
    TST_hr: float=Field(..., description="总睡眠时间，单位为小时")
    Deep_Pct: float=Field(..., description="深度睡眠占比，百分比形式")
    Wake_Freq: float=Field(..., description="夜间醒来频率，单位为次/小时")
    Deep_Sleep_min: float=Field(..., description="深度睡眠时间，单位为分钟")
    summary: str=Field(..., description="睡眠分析总结")
    
def load_raw_sleep_data():
    """
    模拟加载原始睡眠事件数据（JSON格式）。
    """
    raw_data_json = """
        {
        "user_id": "user_test_001",
        "date": "2025-11-01",
        "events": [
            {
            "timestamp": "2025-11-01T23:00:00Z",
            "event_type": "START_SLEEP",
            "duration_sec": 0
            },
            {
            "timestamp": "2025-11-01T23:15:00Z",
            "event_type": "LIGHT_SLEEP",
            "duration_sec": 1800
            },
            {
            "timestamp": "2025-11-01T23:45:00Z",
            "event_type": "DEEP_SLEEP",
            "duration_sec": 3600
            },
            {
            "timestamp": "2025-11-02T00:45:00Z",
            "event_type": "LIGHT_SLEEP",
            "duration_sec": 1800
            },
            {
            "timestamp": "2025-11-02T01:15:00Z",
            "event_type": "WAKE",
            "duration_sec": 300
            },
            {
            "timestamp": "2025-11-02T01:20:00Z",
            "event_type": "DEEP_SLEEP",
            "duration_sec": 2700
            },
            {
            "timestamp": "2025-11-02T02:05:00Z",
            "event_type": "REM_SLEEP",
            "duration_sec": 3600
            },
            {
            "timestamp": "2025-11-02T03:05:00Z",
            "event_type": "LIGHT_SLEEP",
            "duration_sec": 7200
            },
            {
            "timestamp": "2025-11-02T05:05:00Z",
            "event_type": "REM_SLEEP",
            "duration_sec": 1800
            },
            {
            "timestamp": "2025-11-02T07:00:00Z",
            "event_type": "WAKE_UP",
            "duration_sec": 0
            }
        ]
        }
    """
    return json.loads(raw_data_json)

def data_ingest(state:SleepAnalysisState)->SleepAnalysisState:
    # Simulate data ingestion
    
    print("---节点 A： 数据摄取器 ---")
    # raw_data = load_raw_sleep_data()
    input_data = state.get("sleep_data")
    if input_data and isinstance(input_data,dict) and "event" in input_data:
        print("  -> 检测到 API 传入的原始数据，正在处理...")
        raw_data = input_data
    else:
        print("  -> 未检测到有效输入，回退到模拟数据模式...")
        raw_data = load_raw_sleep_data() # 调用之前的模拟函数
    
    total_sleep_time = 0
    wake_count=0
    
    validated_events = []
    for event_data in raw_data['events']:
        try:
            event = SleepEvent(**event_data)
            validated_events.append(event_data.model_dump())
            
            if event_data.event_type not in ["START_SLEEP","WAKE_UP","WAKE"] and event_data.duration_sec:
                total_sleep_time += event_data.duration_sec
                
            if event_data.event_type == "WAKE":
                wake_count += 1
        except Exception as e:
            print(f" -> 数据清洗警告：跳过无效事件 {event_data} - 错误: {e}")
    
    cleaned_data = CleanedSleepData(
        user_id=raw_data['user_id'],
        date=raw_data['date'],
        total_sleep_min=total_sleep_time // 60,
        sleep_cycle_data=validated_events,
        initial_wake_count=wake_count
    )
    
    print(f"  -> 清洗完成。总睡眠时长：{cleaned_data.total_sleep_min} 分钟，夜间醒来次数：{cleaned_data.initial_wake_count}")    
    
    return {"sleep_data": cleaned_data.model_dump(), "metrics": {}, "report_draft": "", "alert_needed": False}

@tool
def python_code_executor(code:str)-> str:
    """
    这里是文档字符串 (Docstring)。
    执行传入的 Python 代码。
    用于复杂的数据计算、统计分析或数据清洗。
    """
    try:
        local_scope={}
        exec(code,{},local_scope)
        
        if 'result' in local_scope:
            return f"代码执行成功，结果：{local_scope['result']}"
        else:
            return "代码执行成功，但未返回结果。"
    except Exception as e:
        return f"代码执行失败，错误类型：{type(e).__name__}错误：{str(e)}"
tools=[python_code_executor]
prompt = hub.pull("hwchase17/openai-tools-agent")
tool_agent = create_tool_calling_agent(llm,tools,prompt)

tool_agent_executor = AgentExecutor(agent=tool_agent, tools=tools, verbose=True)

def tool_analysis_agent(state: SleepAnalysisState)-> SleepAnalysisState:
    print("---节点 B： 工具辅助睡眠分析师 ---")
    data_str = str(state["sleep_data"])
    parser = PydanticOutputParser(pydantic_object=AnalysisMetrics)
    
    format_instructions = parser.get_format_instructions()
    
    # metrics_str = str(state["metrics"])
# 构造给 Agent 的任务提示
    task_prompt = f"""
        你是睡眠数据分析专家。请分析以下数据。
        
        原始数据: {data_str}
        
        任务：
        1. 计算以下指标：总睡眠时长(小时), 深度睡眠占比(%), 每小时醒来次数, 深度睡眠分钟数。
        2. 如果需要累加计算（如计算所有 DEEP_SLEEP 事件的总和），请务必使用 `python_code_executor` 工具来保证准确性，不要心算。
        3. 最后，必须严格按照以下 JSON 格式输出结果，不要输出任何额外的废话：
        
        {format_instructions}
        """
    try:
        agent_result = tool_agent_executor.invoke({"input": task_prompt})
        raw_output = agent_result['output']
        
        try:
            parsed_metrics = parser.parse(raw_output)
        except Exception:
            print(" ->格式解析失败，正在尝试使用LLM修复...")
            fix_prompt = ChatPromptTemplate.from_template(
                "请从以下文本中提取 JSON 数据，使其匹配特定格式。\n\n文本: {text}\n\n格式要求: {format_instructions}"
            )
            fix_chain = fix_prompt | llm | parser
            parser_metrics = fix_chain.invoke({"text":raw_output,"format_instruction":format_instructions})
        
        metrics_dict = parsed_metrics.model_dump()
        print(f"  ->结构化数据获取成功: {metrics_dict}")
        is_abnormal = (parsed_metrics.Deep_Pct<15.0) or \
            (parsed_metrics.TST_hr <7.0 and parsed_metrics.Wake_Freq>0.5)
        print(f"--> 异常警报需求:{is_abnormal}")
        return {"metrics":metrics_dict,"alert_needed":is_abnormal}
    except Exception as e:
        print(f"分析节点发生错误: {e}")
        # 出错时的兜底策略：返回空指标或报错状态
        return {"metrics": {}, "alert_needed": False}
        # sleep_data=state["sleep_data"]
        # total_sleep_time = sleep_data["total_sleep_min"]
        # wake_count = sleep_data["initial_wake_count"]
        # sleep_cycle_data = sleep_data["sleep_cycle_data"]
        
        # deep_sleep_prompt = f"""
        # 这是一个包含睡眠事件的Python列表：{sleep_cycle_data}。
        # 请编写Python代码，计算所有 'DEEP_SLEEP' 事件中 'duration_sec' 的总和，并将结果赋值给一个名为 'result' 的变量。
        # """ 
        # tool_result = tool_agent_executor.invoke({"input": deep_sleep_prompt})
        # deep_sleep_sec = sum(e.get("duration_sec", 0) for e in sleep_cycle_data if e["event_type"] == "DEEP_SLEEP")
        # deep_sleep_min = deep_sleep_sec / 60
        # TST_hr = total_sleep_time / 60
        # deep_percent= (deep_sleep_min / total_sleep_time * 100 if total_sleep_time > 0 else 0)
        # Wake_Freq = wake_count / (total_sleep_time / 60) if total_sleep_time > 0 else 0
        
        # metrics={
        #     "TST_hr": round(TST_hr,2),
        #     "Deep_Pct": round(deep_percent,2),
        #     "Wake_Freq": round(Wake_Freq,1),
        #     "Deep_Sleep_min": round(deep_sleep_min,2)
        # }
        
        # alert_needed = deep_percent < 15 or (TST_hr<7 and wake_count>3)
        
    #     print(f" -> 核心指标: {metrics}, 警报需求: {alert_needed}")
    #     print(f" -> 工具调用结果: {tool_result}")
    
    # except Exception as e:
    #     print(f" Agent Executor 运行失败，错误: {e}")
    #     return state
    
    
def analysis_agent(state: SleepAnalysisState)-> SleepAnalysisState:
    """
    Calculates sleep metrics from raw sleep data to detect if an alert is needed.

    Args:
        state (SleepAnalysisState): _description_

    Returns:
        SleepAnalysisState: _description_
    """
    print("---节点 B： 睡眠分析师 ---")
    sleep_data = state['sleep_data']
    total_sleep_time = sleep_data["total_sleep_min"]
    wake_count = sleep_data["initial_wake_count"]
    sleep_cycle_data = sleep_data["sleep_cycle_data"]
    
    deep_sleep_min = sum(e.get("duration_sec", 0) for e in sleep_cycle_data if e["event_type"] == "DEEP_SLEEP") / 60    
    # deep_sleep_percentage = (sleep_data['deep_sleep_sec'] / sleep_data['duration_sec']) * 100
    
    TST_hr = total_sleep_time / 60
    
    Deep_percent =(deep_sleep_min / total_sleep_time * 100 if total_sleep_time > 0 else 0)
    
    Weak_freq = wake_count / (total_sleep_time / 60) if total_sleep_time > 0 else 0
    
    metrics = {
        "TST_hr": round(TST_hr, 2),
        "Deep_pct": round(Deep_percent, 2),
        "Weak_Freq": round(Weak_freq, 1),
        "Deep_Sleep_min": round(deep_sleep_min, 2),
        
    }
    
    alert_needed = False
    if Deep_percent < 15 or (TST_hr<7 and wake_count>5):
        alert_needed = True
        
    print(f" -> 核心指标: {metrics}, 警报需求: {alert_needed}")
    
    return {"metrics": metrics, "alert_needed": alert_needed, **state}

def report_generator(state: SleepAnalysisState)-> SleepAnalysisState:
    """
    Generates a sleep report based on the calculated metrics.

    Args:
        state (SleepAnalysisState): _description_

    Returns:
        SleepAnalysisState: _description_
    """
    print("---节点 C： 报告生成器 ---")
# 提取所有需要的上下文
    context = {
        "metrics": state["metrics"],
        "data": state["sleep_data"],
        # 如果是循环修订，则加入修订指令
        "revision_instruction": state.get("report_draft", "") if state.get("report_draft", "").startswith("需要修订：") else "无特殊修订要求。"
    }

    # 1. 明确定义提示词模板中的变量
    prompt_template = ChatPromptTemplate.from_messages(
        [
            ("system", 
             "你是一位专业的睡眠健康顾问。根据提供的睡眠指标和数据，撰写一份报告。如果提供了修订指令，请严格按照指令修改报告。"),
            ("user", 
             """
             请分析以下用户的睡眠数据和指标，并生成报告：
             - 原始数据: {data}
             - 关键指标: {metrics}
             - 修订指令: {revision_instruction}
             
             报告要求：总结、评估、给出至少两条可操作的健康建议。
             """)
        ]
    )
    report_chain = (
            RunnablePassthrough.assign(
                metrics=itemgetter("metrics"), 
                data=itemgetter("data"), 
                revision_instruction=itemgetter("revision_instruction")
            ) 
            | prompt_template 
            | llm
        )
        
        # 调用链，传入 context 字典
    report = report_chain.invoke(context)
        
        # ... (后续代码保持不变)
    print(f"  -> LLM 已生成报告 (前100字): {report.content[:100]}...")
        
    return {"report_draft": report.content}

def alert_handler(state: SleepAnalysisState)-> SleepAnalysisState:
    """
    Handles alert generation when sleep metrics indicate potential issues.

    Returns:
        SleepAnalysisState: _description_
    """
    print("---节点 D： 警报处理器 ---")
    metrics = state['metrics']
    
    prompt_template = ChatPromptTemplate.from_messages(
        [
            ("system", 
             "你是一位紧急健康警报系统。你发现用户睡眠数据存在重大异常（如深度睡眠过低或频繁醒来）。请用严肃、明确的语气，简短地指出问题并立即给出具体的、可操作的三项行动方案。"),
            ("user", 
             f"""以下是异常睡眠指标：
             - 深度睡眠占比: {metrics['Deep_Pct']}%
             - 夜间醒来频率: {metrics['Wake_Freq']} 次/小时
             
             请生成紧急警报和行动指南。
             """)
        ]
        )
    alert_chain = prompt_template | llm
    alert_message = alert_chain.invoke({})
    print(f" -> 生成警报信息:\n{alert_message.content[:100]}...")
    
    return {"report_draft": alert_message.content}

def route_decision(state: SleepAnalysisState)-> str:
    """
    Decides the next node based on whether an alert is needed.

    Args:
        state (SleepAnalysisState): _description_

    Returns:
        str: _description_
    """
    if state['alert_needed']:
        print("--- 路由决策：检测到重大异常，导向警报处理器节点 ---")
        return "alert"
    else:
        print( "--- 路由决策：无重大异常，导向报告生成节点 ---")
        return "report"
    
def user_review(state:SleepAnalysisState)-> SleepAnalysisState:
    print("--- 节点 E： 用户反馈审查员 ---")
    current_report = state['report_draft']
    if "中等" in current_report or "疲劳" in current_report:
        feedback = "报告内容较为模糊，希望能有更具体的建议。"
        reveiew_needed = True
    else:
        feedback = "报告内容清晰，建议实用。"
        reveiew_needed = False
    print(f" -> 用户反馈: {feedback}, 需要复审: {reveiew_needed}")
    return {"user_feedback": feedback, "review_needed": reveiew_needed, **state}

def feedback_processor(state:SleepAnalysisState)-> SleepAnalysisState:
    print("--- 节点 F： 反馈处理器 ---")
    if state['review_needed']:
        feedback = state['user_feedback']
        
        prompt_template = ChatPromptTemplate.from_messages([
            ("system", 
            "你是一位睡眠健康顾问。根据用户的反馈，改进并优化之前生成的睡眠报告。"),
            ("user", 
            f"""用户反馈如下：
            - {feedback}
            
            请基于此反馈，优化之前的睡眠报告，使其更具体和实用。
            """)
        ])
        revision_chain = prompt_template | llm
        revision_instruction = revision_chain.invoke({})
        print(f"--> 生成的改进指令:\n{revision_instruction.content}...")
        return{"report_draft":f"需要修订：{revision_instruction.content}", **state}
    
    return state

def route_reveiew_loop(state:SleepAnalysisState)-> str:
    if state['review_needed']:
        print("--- 路由决策：用户反馈需要复审，导向反馈处理器节点 ---")
        return "report"
    else:
        print("--- 路由决策：用户反馈良好，结束工作流 ---")
        return "end"
    
workflow = StateGraph(SleepAnalysisState)
workflow.add_node("ingest", data_ingest)
# workflow.add_node("analysis", analysis_agent)
workflow.add_node("analysis",tool_analysis_agent)
workflow.add_node("report", report_generator)    
workflow.add_node("alert", alert_handler)  
workflow.add_node("review", user_review) 
workflow.add_node("feedback", feedback_processor)

workflow.set_entry_point("ingest")

workflow.add_edge("ingest", "analysis")
workflow.add_conditional_edges(
    "analysis",
    route_decision,
    {
        "alert": "alert",
        "report": "report"
    }
) 

workflow.add_edge("report", "review")
workflow.add_edge("review", "feedback")

workflow.add_conditional_edges(
    "feedback", 
    route_reveiew_loop,
    {
        "re_report": "report",
        "end": END
    }
    )
workflow.add_edge("alert", END)
# app_llm = workflow.compile()

# 运行工作流
# print("\n--- 运行 LangGraph 循环工作流 (模拟用户不满意) ---")
# normal_state = app_llm.invoke({})


# # 输出结果
# print("\n==============================")
# print("✅ 工作流执行完毕。")
# print("⭐ 最终报告内容：")
# print(normal_state["report_draft"])
# print("==============================\n")

## 3. 运行带memory 的agent
memory = MemorySaver()
app_memory =workflow.compile(
    checkpointer=memory,
    interrupt_before= ["review"]
)

if __name__ == "__main__":
    print("正在直接运行 agent.py 进行测试...")
    
    # 这里的代码只有您直接运行 python agent.py 时才会执行
    # 当 python server.py 导入这个文件时，这里会被跳过
    
    thread_config = {"configurable": {"thread_id": "user_888"}}
    print("\n--- 阶段 1: 启动分析并生成初始报告 ---")
    initial_input = {}

    for event in app_memory.stream(initial_input,config=thread_config):
        for key,value in event.items():
            print(f"--> finish step:{key}")
            
    snapshot = app_memory.get_state(thread_config)
    print("\n-- System Stop, waiting feedback from user ---")
    print(f"当前报告草稿: \n{snapshot.values['report_draft'][:100]}...") # 只打印前100字# 运行工作流 - 模拟**异常**数据（会导向 alert 节点）

    user_input_feedback = "我觉得深度睡眠的建议太少，能不能多加一点关于补充镁元素的建议？"
    print(f"\n--- 用户传入反馈: {user_input_feedback} ---")


    print("\n--- 阶段 2: 注入反馈并恢复执行 ---")
    app_memory.update_state(
        thread_config,
        {"user_feedback": user_input_feedback, "review_needed": True} 
        )
    # resume (继续执行): 传入 None (因为我们已经通过 update_state 更新了数据)
    # 系统会从 'review' 节点开始继续执行（或者我们可以跳过 review 节点直接去 feedback 节点，取决于图结构）
    # 在我们的图结构中，'review' 节点原本是用来产生模拟反馈的。
    # 既然我们手动注入了反馈，我们可以直接告诉系统“继续跑”。

    # 注意：由于我们之前定义的 `user_review` 节点是自动生成模拟反馈的，
    # 为了适应 API 模式，通常我们会让 `review` 节点只是一个占位符，或者通过 update_state 后直接运行后续。

    # 这里我们简单地再次调用 stream(None)，它会从断点继续
    for event in app_memory.stream(None, config=thread_config):
        for key, value in event.items():
            print(f"  -> 完成步骤: {key}")

    # 查看最终结果
    final_snapshot = app_memory.get_state(thread_config)
    print("\n==============================")
    print("交互式会话结束。")
    print("最终修订后的报告：")
    print(final_snapshot.values['report_draft'])
    print("==============================\n")
# print("\n--- 运行 LangGraph 工作流 (异常情况) ---")

# # 我们需要手动覆盖初始状态以模拟异常数据
# abnormal_input = {
#     "sleep_data": {
#         "user_id": 102,
#         "date": "2025-10-28",
#         "duration_sec": 28800, # 8小时
#         "wake_count": 9,       # 增加醒来次数
#         "deep_sleep_min": 60,  # 减少深度睡眠 (12.5%)
#         "rem_sleep_min": 120
#     }
# }
# abnormal_state = app_llm.invoke(abnormal_input)

# print("\n==============================")
# print("异常情况工作流执行完毕。")
# print("LLM 生成的最终警报内容：")
# print(abnormal_state["report_draft"])
# print("==============================\n")