from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any
from langchain_core.messages import HumanMessage

from agent import app_memory, SleepAnalysisState 

import uuid
from langgraph.checkpoint.memory import MemorySaver

app = FastAPI(
    title="睡眠健康多智能体 API",
    description="基于 LangGraph + DeepSeek 的睡眠分析与咨询服务",
    version="1.0.0"
)


class SleepEventInput(BaseModel):
    timestamp: str
    event_type: str
    duration_sec: Optional[int] = None

class AnalyzeRequest(BaseModel):
    user_id: str = Field(..., description="用户唯一标识，用于记忆上下文")
    date: str
    events: List[SleepEventInput]

class FeedbackRequest(BaseModel):
    user_id: str = Field(..., description="必须与 /analyze 接口使用的 user_id 一致")
    feedback: str

class AnalysisResponse(BaseModel):
    thread_id: str
    status: str
    report: str
    metrics: Dict[str, Any]
    review_needed: bool

# --- API 接口实现 ---

@app.post("/analyze", response_model=AnalysisResponse)
async def analyze_sleep(request: AnalyzeRequest):
    """
    启动新的睡眠分析任务。
    1. 接收原始数据。
    2. 运行 LangGraph 直到 'review' 断点。
    3. 返回初步报告。
    """
    # 1. 构造配置 (Thread ID)
    # 使用用户 ID 作为 thread_id，这样系统能记住这个用户
    thread_config = {"configurable": {"thread_id": request.user_id}}
    
    # 2. 构造初始状态
    # 注意：我们需要按照 practical_data_ingest 期望的格式构造数据
    # 这里简化处理，直接透传 events 结构，让 ingest 节点去处理
    # 为了适配之前的 load_raw_sleep_data 逻辑，我们构造一个类似的字典
    raw_input_data = {
        "user_id": request.user_id,
        "date": request.date,
        "events": [e.model_dump() for e in request.events]
    }
    
    # 因为我们的 ingest 节点是模拟加载 JSON 的，
    # *如果* 您想让它接受 API 传入的数据，需要微调 ingest 节点：
    # 让 ingest 节点优先检查 state["sleep_data"] 是否已经有值，
    # 或者我们直接跳过 ingest 节点，直接把清洗好的数据塞进 state。
    
    # 为了最简单集成，我们假设您的 ingest 节点已经修改为：
    # "如果 state['sleep_data'] 不为空，则直接使用，否则加载模拟数据"
    # 或者，我们在这里把数据直接作为 'sleep_data' 的一部分传入，但这需要 ingest 节点支持。
    
    # 最佳实践：
    # 我们可以直接 update_state 来初始化数据，但这比较复杂。
    # 简单方案：我们将 raw_input_data 放入 input 字典，
    # 并假设您的 LangGraph 入口能处理它。
    
    # *为了让本示例跑通，我们假设您修改了 practical_data_ingest *
    # *使其能接收 state.get("raw_input")*
    
    initial_state = {
        "sleep_data": raw_input_data, # 假设您的节点能处理这个
        "metrics": {},
        "report_draft": "",
        "alert_needed": False
    }

    try:
        # 3. 运行图 (Stream 到断点)
        # 我们使用 invoke 的话它会一直跑到断点停下
        # 这里的 input 字典会合并到 State 中
        
        # 注意：第一次运行，我们需要把 input 塞进去
        # 由于这里不能直接 invoke 到一半，我们用 stream 只要最后一个状态
        final_state = None
        for event in app_memory.stream(initial_state, config=thread_config):
            pass # 消耗流，直到暂停
        
        # 4. 获取暂停时的快照 (Snapshot)
        snapshot = app_memory.get_state(thread_config)
        
        if not snapshot.values:
             raise HTTPException(status_code=500, detail="工作流未能生成有效状态")

        # 5. 提取结果
        current_report = snapshot.values.get("report_draft", "生成中...")
        current_metrics = snapshot.values.get("metrics", {})
        
        return AnalysisResponse(
            thread_id=request.user_id,
            status="paused_for_review", # 状态：等待审核
            report=current_report,
            metrics=current_metrics,
            review_needed=True 
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"分析过程出错: {str(e)}")


@app.post("/feedback", response_model=AnalysisResponse)
async def process_feedback(request: FeedbackRequest):
    """
    提交用户反馈，恢复工作流执行。
    1. 更新状态 (注入 user_feedback)。
    2. 恢复运行 LangGraph。
    3. 返回修订后的报告。
    """
    thread_config = {"configurable": {"thread_id": request.user_id}}
    
    # 1. 检查是否存在该线程的历史状态
    snapshot = app_memory.get_state(thread_config)
    if not snapshot.values:
        raise HTTPException(status_code=404, detail="未找到该用户的会话，请先调用 /analyze")

    try:
        # 2. 更新状态 (注入反馈)
        app_memory.update_state(
            thread_config,
            {
                "user_feedback": request.feedback,
                "review_needed": True # 强制标记为需要修订
            }
        )
        
        # 3. 恢复运行 (Resume)
        # 传入 None，图会从断点继续执行
        for event in app_memory.stream(None, config=thread_config):
            pass
            
        # 4. 获取最终结果
        final_snapshot = app_memory.get_state(thread_config)
        final_report = final_snapshot.values.get("report_draft", "")
        final_metrics = final_snapshot.values.get("metrics", {})
        
        return AnalysisResponse(
            thread_id=request.user_id,
            status="completed", # 状态：完成
            report=final_report,
            metrics=final_metrics,
            review_needed=False
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"反馈处理出错: {str(e)}")

# --- 启动服务 ---
if __name__ == "__main__":
    import uvicorn
    # 启动 API 服务，端口 8000
    uvicorn.run(app, host="0.0.0.0", port=8000)