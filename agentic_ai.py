from langgraph.graph import StateGraph, END, MessagesState
from langgraph.prebuilt import ToolNode
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, AIMessage
from langchain.tools import tool
import yfinance as yf


# =====================================================
# TOOL
# =====================================================
@tool
def get_stock_price(symbol: str) -> str:
    """
    Get latest stock price using Yahoo Finance.
    Supports:
    - US stocks: AAPL, TSLA
    - Indian stocks: RELIANCE.NS, TCS.NS
    """
    ticker = yf.Ticker(symbol)
    data = ticker.history(period="1d")

    if data.empty:
        return f"No price data found for {symbol}"

    price = round(data["Close"].iloc[-1], 2)
    return f"{symbol} current price is {price}"


# =====================================================
# LLM (TOOLS BOUND)
# =====================================================
llm = ChatOpenAI(
    model="gpt-4o-mini",
    temperature=0
).bind_tools([get_stock_price])


# =====================================================
# LLM NODE
# =====================================================
def llm_node(state: MessagesState):
    response = llm.invoke(state["messages"])
    return {"messages": [response]}


# =====================================================
# ROUTER
# =====================================================
def route(state: MessagesState):
    last = state["messages"][-1]
    if isinstance(last, AIMessage) and last.tool_calls:
        return "tools"
    return END


# =====================================================
# GRAPH
# =====================================================
graph = StateGraph(MessagesState)

graph.add_node("llm", llm_node)
graph.add_node("tools", ToolNode([get_stock_price]))

graph.set_entry_point("llm")
graph.add_conditional_edges("llm", route)
graph.add_edge("tools", "llm")

agent = graph.compile()


# =====================================================
# RUN
# =====================================================
def run_query(symbol: str):
    prompt = f"""Get current stock price of Stock: {symbol}"""
    result = agent.invoke(
        {"messages": [HumanMessage(content=prompt)]}
    )
    return result["messages"][-1].content



def get_techchain(symbol: str):
    tech_prompt = f"""
    You are a technical analyst.

    Using the OHLCV data, identify:
    - Trend (Bullish/Bearish/Sideways)
    - Support levels
    - Resistance levels

    Stock: {symbol}
    """

    result = agent.invoke(
        {"messages": [HumanMessage(content=tech_prompt)]}
    )

    return result["messages"][-1].content
#print(get_techchain())



def get_newschain(symbol: str):
    news_prompt = f"""
    You are a financial news analyst.
    Based on recent global trends and company sentiment,
    assess whether sentiment is Bullish, Bearish, or Neutral for {symbol}.
    """

    result = agent.invoke(
        {"messages": [HumanMessage(content=news_prompt)]}
    )

    return result["messages"][-1].content

#print(get_newschain())


def get_riskchain(symbol: str):
    risk_prompt = f"""
    Assess the risk level (Low / Medium / High) for {symbol}
    considering:
    - Price volatility
    - Macroeconomic trends
    - Market uncertainty
    """

    result = agent.invoke(
        {"messages": [HumanMessage(content=risk_prompt)]}
    )

    return result["messages"][-1].content

#print(get_riskchain())


def run_agentic_system(symbol):
    
    stock_price = run_query(symbol)
    tech_analysis = get_techchain(symbol)
    news_analysis = get_newschain(symbol)

    combined = f"""
    Stock Price:
    {stock_price}

    Technical Analysis:
    {tech_analysis}

    News Sentiment:
    {news_analysis}
    """

    risk = get_riskchain(symbol)

    decision_prompt = f"""
    Based on the following analysis, give a BUY / HOLD / SELL recommendation.

    {combined}

    Risk Level:
    {risk}
    """

    result = agent.invoke(
        {"messages": [HumanMessage(content=decision_prompt)]}
    )

    return {
        "Stock": symbol,
        "Stock Price": stock_price,
        "Technical": tech_analysis,
        "Sentiment": news_analysis,
        "Risk": risk,
        "Decision": result["messages"][-1].content
    }


import streamlit as st

st.title("📈 Agentic AI Stock Advisor")

symbol = st.text_input("Enter Stock Symbol", "AAPL")

if st.button("Analyze"):
    with st.spinner("Agents are thinking..."):
        output = run_agentic_system(symbol)

    for key, value in output.items():
        st.subheader(key)
        st.write(value)
