import streamlit as st
import yfinance as yf
import pandas as pd
import matplotlib.pyplot as plt
import google.generativeai as genai
from typing import List, Dict, Optional, Any, Tuple
import logging

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Configure page
st.set_page_config(page_title="AI Investment Agent", layout="wide")
st.title("AI Investment Agent 📈🤖")
st.caption("This app allows you to compare the performance of up to 4 stocks from top 500 global markets .")

# Initialize and configure Gemini API with error handling
try:
    genai.configure(api_key=st.secrets["GEMINI_API_KEY"])
except Exception as e:
    logger.error(f"Failed to configure Gemini API: {e}")
    st.error("Failed to configure AI analysis component. Please check your API key configuration.")

class StockData:
    """Class to handle stock data operations"""
    
    @staticmethod
    @st.cache_data(show_spinner=False, ttl=3600) 
    def get_top_stocks() -> List[str]:
        # Example static ticker sets — ideally you'd use an API to get constituents of each index
        sp500_sample = [
            "AAPL", "MSFT", "AMZN", "GOOGL", "META", "NVDA", "TSLA", "JPM", "JNJ", "V", 
            "UNH", "HD", "PG", "MA", "BAC", "XOM", "DIS", "PFE", "KO", "PEP"
        ]
        nifty50_sample = [
            "RELIANCE.BO", "TCS.BO", "HDFCBANK.BO", "INFY.BO", "HINDUNILVR.BO", "ICICIBANK.BO", 
            "SBIN.BO", "BAJFINANCE.BO", "KOTAKBANK.BO", "ITC.BO"
        ]
        others = [
            "BP.L", "HSBA.L", "BAYN.DE", "SAP.DE", "7203.T", "6758.T", "9984.T", "NESN.SW", "ASML.AS", "BABA"
        ]
        
        combined = list(set(sp500_sample + nifty50_sample + others))
        
        stock_data = []
        for symbol in combined:
            try:
                ticker = yf.Ticker(symbol)
                info = ticker.info
                market_cap = info.get("marketCap", None)
                name = info.get("shortName", symbol)
                if market_cap:
                    stock_data.append({
                        "symbol": symbol,
                        "name": name,
                        "market_cap": market_cap
                    })
            except Exception as e:
                logger.warning(f"Error fetching data for {symbol}: {e}")
                continue

        top_stocks = sorted(stock_data, key=lambda x: x["market_cap"], reverse=True)[:500]
        options = [f"{s['symbol']} ({s['name']})" for s in top_stocks]
        return options

    @staticmethod
    def get_stock_price(symbol: str, period: str = "1y") -> Optional[pd.DataFrame]:
        try:
            # For Indian stocks, check if suffix already present
            if any(x in symbol for x in ['.BO', '.NS']):
                ticker_symbol = symbol
            else:
                ticker_symbol = symbol
                    
            ticker = yf.Ticker(ticker_symbol)
            hist = ticker.history(period=period)
            
            # If data is empty and no suffix, try BSE and NSE for Indian stocks
            if hist.empty and not any(x in symbol for x in ['.BO', '.NS']):
                # Try BSE
                ticker = yf.Ticker(f"{symbol}.BO")
                hist = ticker.history(period=period)
                
                # If still empty, try NSE
                if hist.empty:
                    ticker = yf.Ticker(f"{symbol}.NS")
                    hist = ticker.history(period=period)
                    if not hist.empty:
                        st.info(f"Found {symbol} on NSE")
                else:
                    st.info(f"Found {symbol} on BSE")
            
            return hist
        except Exception as e:
            logger.error(f"Error fetching price data for {symbol}: {e}")
            st.error(f"Error fetching price data for {symbol}")
            return None

    @staticmethod
    def get_stock_fundamentals(symbol: str) -> Optional[pd.DataFrame]:
        try:
            if any(x in symbol for x in ['.BO', '.NS']):
                ticker_symbol = symbol
            else:
                ticker_symbol = symbol
                    
            ticker = yf.Ticker(ticker_symbol)
            info = ticker.info
            
            if (info is None or len(info) < 5) and not any(x in symbol for x in ['.BO', '.NS']):
                ticker = yf.Ticker(f"{symbol}.BO")
                info = ticker.info
                
                if info is None or len(info) < 5:
                    ticker = yf.Ticker(f"{symbol}.NS")
                    info = ticker.info
            
            if info is None or len(info) < 5:
                return None
            
            metrics = [
                "Market Cap", "P/E Ratio", "Forward P/E", 
                "PEG Ratio", "Price-to-Book", "Dividend Yield (%)",
                "52 Week High", "52 Week Low", "50-Day Moving Average",
                "200-Day Moving Average", "Beta", "Return on Equity"
            ]
            
            values = [
                info.get("marketCap", "N/A"),
                info.get("trailingPE", "N/A"),
                info.get("forwardPE", "N/A"),
                info.get("pegRatio", "N/A"),
                info.get("priceToBook", "N/A"),
                StockData._format_percentage(info.get("dividendYield")),
                info.get("fiftyTwoWeekHigh", "N/A"),
                info.get("fiftyTwoWeekLow", "N/A"),
                info.get("fiftyDayAverage", "N/A"),
                info.get("twoHundredDayAverage", "N/A"),
                info.get("beta", "N/A"),
                StockData._format_percentage(info.get("returnOnEquity"))
            ]
            
            fundamentals = {
                "Metric": metrics,
                "Value": values
            }
            return pd.DataFrame(fundamentals)
        except Exception as e:
            logger.error(f"Error fetching fundamentals for {symbol}: {e}")
            st.error(f"Error fetching fundamentals for {symbol}")
            return None
    
    @staticmethod
    def _format_percentage(value: Optional[float]) -> Any:
        """Format percentage values properly"""
        if value is None:
            return "N/A"
        return round(value * 100, 2)


class InvestmentAnalysis:
    
    @staticmethod
    def generate_analysis(data: Dict[str, Dict[str, Any]]) -> str:
        # Get all stock symbols
        stock_symbols = [data[f"stock{i+1}"]["symbol"] for i in range(len(data))]
        
        # Create prompt introduction
        if len(stock_symbols) == 2:
            prompt_intro = f"I need a detailed investment comparison between {stock_symbols[0]} and {stock_symbols[1]}."
        else:
            prompt_intro = f"I need a detailed investment comparison among {', '.join(stock_symbols[:-1])}, and {stock_symbols[-1]}."
        
        data_section = InvestmentAnalysis._build_data_section(data)
      
        prompt = f"""
        {prompt_intro} Here is the data:
        {data_section}
        
        Please provide a detailed comparison addressing:
        1. Performance Comparison
            a)Historical returns 
            b)Volatility metrics (standard deviation, Sharpe ratio)
            c)Benchmark comparisons

        2. Fundamental Analysis
            a)Business model or underlying structure
            b)Revenue and profit trends (if applicable)
            c)Key ratios or metrics (P/E, P/B, dividend yield, NAV, etc.)

        3. Risk Assessment
            a)Market risk
            b)Credit or counterparty risk (if applicable)
            c)Liquidity risk
            d)Regulatory or geopolitical exposure

        4. Future Outlook
            a)Sector trends
            b)Macro-economic influences
            c)Innovation, catalysts, or headwinds

        5. Investment Recommendation
            a)Summary of strengths and weaknesses
            b)Best-case, worst-case, and most likely scenario
            c)Suggested investor profile (conservative, aggressive, etc.)
            d)Long-term vs short-term strategy
            e)Gains possible after 2 years
            f) Personal recommendation

        When comparing these stocks, highlight the strongest performer and the most promising for investment.
        Format your response in markdown with headers, tables, and bullet points where appropriate.
        """
        
        try:
            model = genai.GenerativeModel('gemini-2.0-flash-lite')
            response = model.generate_content(prompt)
            return response.text
        except Exception as e:
            logger.error(f"Error generating analysis: {e}")
            return "**Error generating analysis.** Please try again with different stocks or check your API key."
    
    @staticmethod
    def _build_data_section(data: Dict[str, Dict[str, Any]]) -> str:
        data_section = ""
        for i, stock_key in enumerate(data.keys()):
            symbol = data[stock_key]["symbol"]
            
            if data[stock_key]["price_data"] is None or data[stock_key]["price_data"].empty:
                data_section += f"\n{symbol} price data: Not available\n"
                continue
                
            price_data = data[stock_key]["price_data"]["Close"]
            start_price = price_data.iloc[0]
            end_price = price_data.iloc[-1]
            percent_change = round((end_price / start_price - 1) * 100, 2)
            trend = "Up" if end_price > start_price else "Down"
            
            data_section += f"\n{symbol} price trend: {trend} ({percent_change}% change over the past year)\n"
            
            if data[stock_key]["fundamentals"] is not None and not data[stock_key]["fundamentals"].empty:
                try:
                    data_section += f"\n{symbol} fundamentals:\n"
                    fundamentals = data[stock_key]["fundamentals"]
                    for i in range(min(6, len(fundamentals))):
                        metric = fundamentals["Metric"].iloc[i]
                        value = fundamentals["Value"].iloc[i]
                        data_section += f"- {metric}: {value}\n"
                except (IndexError, KeyError) as e:
                    logger.warning(f"Error processing fundamentals for {symbol}: {e}")
                    data_section += f"- Some fundamental data not available\n"
            else:
                data_section += f"\n{symbol} fundamentals: Not available\n"
        
        return data_section
    
    @staticmethod
    def plot_price_comparison(comparison_data: Dict[str, Dict[str, Any]]) -> Tuple[plt.Figure, plt.Axes]:
        fig, ax = plt.subplots(figsize=(12, 6))
        
        # Choose colors for each stock line
        colors = ['blue', 'red', 'green', 'purple']
        
        # Normalize prices for better comparison (start at 100)
        for i, stock_key in enumerate(comparison_data.keys()):
            if comparison_data[stock_key]["price_data"] is not None and not comparison_data[stock_key]["price_data"].empty:
                stock_prices = comparison_data[stock_key]["price_data"]["Close"]
                stock_normalized = stock_prices / stock_prices.iloc[0] * 100
                ax.plot(stock_normalized, label=comparison_data[stock_key]["symbol"], color=colors[i % len(colors)])
        
        ax.set_title("Price Performance Comparison (Normalized to 100)")
        ax.set_ylabel("Normalized Price")
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        return fig, ax


class StockApp:
    def __init__(self):
        # Initialize session state for tracking number of stocks
        if 'num_stocks' not in st.session_state:
            st.session_state.num_stocks = 2  
        
        self.all_stocks = StockData.get_top_stocks()
    
    def run(self):
        stock_symbols = self._create_stock_inputs()
        
        # Buttons to add/remove stock fields
        self._create_control_buttons()
        
        start_analysis = st.button("Start Analysis", type="primary")
        
        valid_symbols = [s for s in stock_symbols if s]
        if len(valid_symbols) >= 2 and start_analysis:
            self._perform_analysis(valid_symbols)
        elif len(valid_symbols) < 2 and start_analysis:
            st.info("Please select at least two valid stock symbols to start analysis")
    
    def _create_stock_inputs(self) -> List[str]:
        stock_symbols = []
        cols = st.columns(st.session_state.num_stocks)
        
        for i in range(st.session_state.num_stocks):
            with cols[i]:
                stock_symbol = st.selectbox(
                    f"Stock {i+1} symbol",
                    options=[""] + self.all_stocks,
                    key=f"stock_{i}",
                    index=0
                )
                symbol = stock_symbol.split(" ")[0] if stock_symbol else ""
                stock_symbols.append(symbol)
        
        return stock_symbols
    
    def _create_control_buttons(self):
        col1, col2 = st.columns([1, 6])
        with col1:
            if st.session_state.num_stocks < 4:
                st.button("+ Add Stock", on_click=self._add_stock, key="add_stock")
            if st.session_state.num_stocks > 2:
                st.button("- Remove Stock", on_click=self._remove_stock, key="remove_stock")
    
    def _add_stock(self):
        if st.session_state.num_stocks < 4:
            st.session_state.num_stocks += 1
    
    def _remove_stock(self):
        if st.session_state.num_stocks > 2:  
            st.session_state.num_stocks -= 1
    
    def _perform_analysis(self, valid_symbols: List[str]):
        with st.spinner(f"Analyzing {', '.join(valid_symbols)}..."):
            
            comparison_data = {}
            for i, symbol in enumerate(valid_symbols):
                comparison_data[f"stock{i+1}"] = {
                    "symbol": symbol,
                    "price_data": StockData.get_stock_price(symbol),
                    "fundamentals": StockData.get_stock_fundamentals(symbol)
                }
            
            has_price_data = any(
                data["price_data"] is not None and not data["price_data"].empty 
                for data in comparison_data.values()
            )
            
            if has_price_data:
                st.subheader("Price Comparison")
                fig, _ = InvestmentAnalysis.plot_price_comparison(comparison_data)
                st.pyplot(fig)
                
                # Show fundamentals comparison
                st.subheader("Fundamental Comparison")
                self._display_fundamentals(comparison_data)
                
                st.subheader("AI Investment Analysis")
                analysis = InvestmentAnalysis.generate_analysis(comparison_data)
                st.markdown(analysis)
            else:
                st.error("Could not retrieve price data for any of the selected stocks. Please check the stock symbols and try again.")
    
    def _display_fundamentals(self, comparison_data: Dict[str, Dict[str, Any]]):
        fundamental_cols = st.columns(len(comparison_data))
        
        for i, (stock_key, stock_data) in enumerate(comparison_data.items()):
            with fundamental_cols[i]:
                st.markdown(f"**{stock_data['symbol']} Fundamentals**")
                if stock_data["fundamentals"] is not None:
                    st.dataframe(stock_data["fundamentals"], use_container_width=True)
                else:
                    st.write("Fundamentals data not available")


if __name__ == "__main__":
    app = StockApp()
    app.run()