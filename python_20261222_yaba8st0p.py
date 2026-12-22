"""
Trend Following Bot with Trailing Stop
Стратегия трендового следования с адаптивным трейлинг-стопом
Оптимизирована для 15-минутных таймфреймов на MOEX
"""

import pandas as pd
import numpy as np
from datetime import datetime
import logging
from typing import Tuple, Optional, Dict, List
import matplotlib.pyplot as plt

# Настройка логирования
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class PositionManager:
    """
    Управление позицией с многоуровневым трейлинг-стопом и безубытком
    """
    
    def __init__(
        self,
        entry_price: float,
        atr_at_entry: float,
        trailing_levels: List[Tuple[float, float]] = None
    ):
        self.entry_price = entry_price
        self.atr_at_entry = atr_at_entry
        self.highest_price = entry_price
        self.breakeven_activated = False
        
        # Начальный стоп на 2 ATR от входа
        self.current_stop = entry_price - (2.0 * atr_at_entry)
        self.initial_stop = self.current_stop
        
        # Уровни трейлинга: (процент прибыли, процент отступа от максимума)
        # Оптимизировано для 15-минуток
        self.trailing_levels = trailing_levels or [
            (0.8, 0.4),   # При 0.8% прибыли стоп на 0.4% ниже максимума
            (1.2, 0.8),   # При 1.2% прибыли стоп на 0.8% ниже
            (1.8, 1.2),   # При 1.8% прибыли стоп на 1.2% ниже
            (2.5, 1.8),   # При 2.5% прибыли стоп на 1.8% ниже
        ]
        
    def update(self, current_price: float, current_atr: float) -> float:
        """
        Обновляет стоп-лосс на основе текущей цены и ATR
        
        Args:
            current_price: Текущая цена
            current_atr: Текущее значение ATR
            
        Returns:
            Обновленное значение стоп-лосса
        """
        # Обновляем максимум
        if current_price > self.highest_price:
            self.highest_price = current_price
        
        # Рассчитываем текущую прибыль в %
        profit_percent = ((current_price - self.entry_price) / self.entry_price) * 100
        
        # Проверяем уровни трейлинга
        for profit_threshold, stop_distance in self.trailing_levels:
            if profit_percent >= profit_threshold:
                # Новый стоп = максимум - расстояние
                new_stop = self.highest_price - (stop_distance / 100 * self.entry_price)
                
                # Стоп может только расти, никогда не опускается
                if new_stop > self.current_stop:
                    self.current_stop = new_stop
                    
                    # Активируем безубыток при первом срабатывании трейлинга
                    if not self.breakeven_activated:
                        self.breakeven_activated = True
                        logger.info(f"🔒 Безубыток активирован. Стоп: {self.current_stop:.2f}")
        
        # Дополнительный ATR-based трейлинг (адаптивный к волатильности)
        atr_stop = current_price - (1.5 * current_atr)
        if atr_stop > self.current_stop:
            self.current_stop = atr_stop
        
        return self.current_stop
    
    def check_exit(self, current_price: float) -> Tuple[bool, float]:
        """
        Проверяет нужно ли закрывать позицию
        
        Returns:
            (should_exit, profit_percent)
        """
        if current_price <= self.current_stop:
            profit_percent = ((current_price - self.entry_price) / self.entry_price) * 100
            return True, profit_percent
        return False, 0.0


class TrendFollowingStrategy:
    """
    Основная стратегия трендового следования
    """
    
    def __init__(self, config: Dict):
        # Параметры стратегии
        self.ADX_TREND_THRESHOLD = config.get('ADX_TREND_THRESHOLD', 25)
        self.ADX_HYSTERESIS_CANDLES = config.get('ADX_HYSTERESIS_CANDLES', 2)
        self.VOLUME_SPIKE_FACTOR = config.get('VOLUME_SPIKE_FACTOR', 1.5)
        self.MA_FAST_PERIOD = config.get('MA_FAST_PERIOD', 9)
        self.MA_SLOW_PERIOD = config.get('MA_SLOW_PERIOD', 21)
        self.TREND_FILTER_MA_PERIOD = config.get('TREND_FILTER_MA_PERIOD', 100)
        self.RSI_OVERBOUGHT = config.get('RSI_OVERBOUGHT', 70)
        self.RSI_OVERSOLD = config.get('RSI_OVERSOLD', 30)
        self.MIN_CANDLES_FOR_SIGNAL = config.get('MIN_CANDLES_FOR_SIGNAL', 60)
        
        # Параметры управления рисками
        self.COMMISSION_PERCENT = config.get('COMMISSION_PERCENT', 0.14)
        self.MAX_SLIPPAGE_PERCENT = config.get('MAX_SLIPPAGE_PERCENT', 0.05)
        
        # Состояние
        self.position_manager = None
        self.entry_price = None
        self.entry_time = None
        
        # Статистика
        self.trades = []
        self.equity_curve = []
        
    def calculate_adx(self, data: pd.DataFrame, period: int = 14) -> pd.Series:
        """Расчет ADX (Average Directional Index)"""
        high = data['high']
        low = data['low']
        close = data['close']
        
        plus_dm = high.diff()
        minus_dm = -low.diff()
        
        plus_dm = plus_dm.where((plus_dm > minus_dm) & (plus_dm > 0), 0.0)
        minus_dm = minus_dm.where((minus_dm > plus_dm) & (minus_dm > 0), 0.0)
        
        tr1 = high - low
        tr2 = abs(high - close.shift())
        tr3 = abs(low - close.shift())
        tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
        
        atr = tr.rolling(window=period).mean()
        plus_di = 100 * (plus_dm.rolling(window=period).mean() / atr)
        minus_di = 100 * (minus_dm.rolling(window=period).mean() / atr)
        
        dx = 100 * abs(plus_di - minus_di) / (plus_di + minus_di)
        adx = dx.rolling(window=period).mean()
        
        return adx
    
    def calculate_rsi(self, data: pd.Series, period: int = 14) -> pd.Series:
        """Расчет RSI (Relative Strength Index)"""
        delta = data.diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
        
        rs = gain / loss
        rsi = 100 - (100 / (1 + rs))
        
        return rsi
    
    def calculate_atr(self, data: pd.DataFrame, period: int = 14) -> pd.Series:
        """Расчет ATR (Average True Range)"""
        high = data['high']
        low = data['low']
        close = data['close']
        
        tr1 = high - low
        tr2 = abs(high - close.shift())
        tr3 = abs(low - close.shift())
        tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
        
        atr = tr.rolling(window=period).mean()
        return atr
    
    def check_entry_signal(self, data: pd.DataFrame, index: int) -> Tuple[bool, float]:
        """
        Проверка сигнала на вход в позицию
        
        Returns:
            (signal, current_price)
        """
        if index < self.MIN_CANDLES_FOR_SIGNAL:
            return False, 0.0
        
        current_data = data.iloc[:index+1]
        current_price = data['close'].iloc[index]
        
        # Рассчитываем индикаторы
        adx = self.calculate_adx(current_data, period=14)
        ma_fast = current_data['close'].rolling(window=self.MA_FAST_PERIOD).mean()
        ma_slow = current_data['close'].rolling(window=self.MA_SLOW_PERIOD).mean()
        ma_trend = current_data['close'].rolling(window=self.TREND_FILTER_MA_PERIOD).mean()
        rsi = self.calculate_rsi(current_data['close'], period=14)
        volume_avg = current_data['volume'].rolling(window=20).mean()
        
        # Проверяем наличие данных
        if (adx.iloc[-1] != adx.iloc[-1] or  # NaN check
            ma_fast.iloc[-1] != ma_fast.iloc[-1] or
            ma_slow.iloc[-1] != ma_slow.iloc[-1] or
            ma_trend.iloc[-1] != ma_trend.iloc[-1] or
            rsi.iloc[-1] != rsi.iloc[-1] or
            volume_avg.iloc[-1] != volume_avg.iloc[-1]):
            return False, 0.0
        
        current_volume = data['volume'].iloc[index]
        
        # Условия входа
        trend_strong = adx.iloc[-1] > self.ADX_TREND_THRESHOLD
        ma_bullish = ma_fast.iloc[-1] > ma_slow.iloc[-1]
        above_trend_ma = current_price > ma_trend.iloc[-1]
        volume_spike = current_volume > (self.VOLUME_SPIKE_FACTOR * volume_avg.iloc[-1])
        not_overbought = rsi.iloc[-1] < self.RSI_OVERBOUGHT
        
        if all([trend_strong, ma_bullish, above_trend_ma, volume_spike, not_overbought]):
            return True, current_price
        
        return False, 0.0
    
    def open_position(self, price: float, atr: float, timestamp: datetime):
        """Открытие позиции"""
        self.entry_price = price
        self.entry_time = timestamp
        self.position_manager = PositionManager(price, atr)
        logger.info(f"📈 Вход в позицию по {price:.2f} в {timestamp}")
    
    def close_position(self, price: float, timestamp: datetime, reason: str):
        """Закрытие позиции"""
        profit_percent = ((price - self.entry_price) / self.entry_price) * 100
        net_profit = profit_percent - self.COMMISSION_PERCENT
        
        trade = {
            'entry_time': self.entry_time,
            'exit_time': timestamp,
            'entry_price': self.entry_price,
            'exit_price': price,
            'profit_percent': profit_percent,
            'net_profit_percent': net_profit,
            'reason': reason
        }
        
        self.trades.append(trade)
        logger.info(f"🚪 Выход из позиции по {price:.2f} в {timestamp}. "
                   f"Прибыль: {profit_percent:.2f}% (нетто: {net_profit:.2f}%). Причина: {reason}")
        
        self.position_manager = None
        self.entry_price = None
        self.entry_time = None
    
    def run_backtest(self, data: pd.DataFrame) -> Dict:
        """
        Запуск бэктеста на исторических данных
        
        Args:
            data: DataFrame с колонками ['timestamp', 'open', 'high', 'low', 'close', 'volume']
            
        Returns:
            Статистика бэктеста
        """
        logger.info(f"🚀 Запуск бэктеста на {len(data)} свечах")
        
        for i in range(len(data)):
            current_price = data['close'].iloc[i]
            current_time = data['timestamp'].iloc[i]
            current_atr = self.calculate_atr(data.iloc[:i+1], period=14).iloc[-1]
            
            # Если нет позиции - ищем вход
            if self.position_manager is None:
                signal, entry_price = self.check_entry_signal(data, i)
                if signal:
                    self.open_position(entry_price, current_atr, current_time)
            
            # Если есть позиция - управляем
            else:
                # Обновляем трейлинг-стоп
                self.position_manager.update(current_price, current_atr)
                
                # Проверяем выход
                should_exit, profit_percent = self.position_manager.check_exit(current_price)
                if should_exit:
                    self.close_position(current_price, current_time, "Stop Loss")
            
            # Записываем equity curve
            if self.position_manager is not None:
                unrealized_pnl = ((current_price - self.entry_price) / self.entry_price) * 100
                self.equity_curve.append(unrealized_pnl)
            else:
                self.equity_curve.append(0)
        
        # Рассчитываем статистику
        stats = self.calculate_statistics()
        return stats
    
    def calculate_statistics(self) -> Dict:
        """Расчет статистики торговли"""
        if not self.trades:
            return {'total_trades': 0}
        
        trades_df = pd.DataFrame(self.trades)
        
        total_trades = len(trades_df)
        winning_trades = len(trades_df[trades_df['net_profit_percent'] > 0])
        losing_trades = len(trades_df[trades_df['net_profit_percent'] <= 0])
        
        win_rate = (winning_trades / total_trades) * 100 if total_trades > 0 else 0
        
        avg_profit = trades_df[trades_df['net_profit_percent'] > 0]['net_profit_percent'].mean() if winning_trades > 0 else 0
        avg_loss = trades_df[trades_df['net_profit_percent'] <= 0]['net_profit_percent'].mean() if losing_trades > 0 else 0
        
        profit_factor = abs(avg_profit / avg_loss) if avg_loss != 0 else 0
        
        total_profit = trades_df['net_profit_percent'].sum()
        
        # Максимальная просадка
        equity_series = pd.Series(self.equity_curve)
        running_max = equity_series.cummax()
        drawdown = equity_series - running_max
        max_drawdown = drawdown.min()
        
        stats = {
            'total_trades': total_trades,
            'winning_trades': winning_trades,
            'losing_trades': losing_trades,
            'win_rate_percent': win_rate,
            'avg_profit_percent': avg_profit,
            'avg_loss_percent': avg_loss,
            'profit_factor': profit_factor,
            'total_profit_percent': total_profit,
            'max_drawdown_percent': max_drawdown,
            'trades': self.trades
        }
        
        return stats
    
    def print_statistics(self, stats: Dict):
        """Вывод статистики в консоль"""
        if stats['total_trades'] == 0:
            logger.warning("⚠️ Нет сделок для анализа")
            return
        
        logger.info("\n" + "="*60)
        logger.info("📊 СТАТИСТИКА ТОРГОВЛИ")
        logger.info("="*60)
        logger.info(f"Всего сделок: {stats['total_trades']}")
        logger.info(f"Прибыльных: {stats['winning_trades']} ({stats['win_rate_percent']:.1f}%)")
        logger.info(f"Убыточных: {stats['losing_trades']}")
        logger.info("-"*60)
        logger.info(f"Средняя прибыль: {stats['avg_profit_percent']:.2f}%")
        logger.info(f"Средний убыток: {stats['avg_loss_percent']:.2f}%")
        logger.info(f"Profit Factor: {stats['profit_factor']:.2f}")
        logger.info("-"*60)
        logger.info(f"Общая прибыль: {stats['total_profit_percent']:.2f}%")
        logger.info(f"Максимальная просадка: {stats['max_drawdown_percent']:.2f}%")
        logger.info("="*60 + "\n")
    
    def plot_results(self, data: pd.DataFrame, stats: Dict):
        """Визуализация результатов"""
        fig, axes = plt.subplots(3, 1, figsize=(14, 10))
        
        # График цены с точками входа/выхода
        ax1 = axes[0]
        ax1.plot(data['timestamp'], data['close'], label='Цена', alpha=0.7)
        
        for trade in stats['trades']:
            ax1.scatter(trade['entry_time'], trade['entry_price'], 
                       color='green', marker='^', s=100, zorder=5)
            ax1.scatter(trade['exit_time'], trade['exit_price'], 
                       color='red', marker='v', s=100, zorder=5)
        
        ax1.set_title('Цена с точками входа/выхода')
        ax1.set_ylabel('Цена')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Equity curve
        ax2 = axes[1]
        ax2.plot(data['timestamp'][:len(self.equity_curve)], 
                self.equity_curve, label='Equity Curve', color='blue')
        ax2.axhline(y=0, color='red', linestyle='--', alpha=0.5)
        ax2.set_title('Кривая капитала (накопленная прибыль %)')
        ax2.set_ylabel('Прибыль %')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        # Распределение прибылей/убытков
        ax3 = axes[2]
        profits = [t['net_profit_percent'] for t in stats['trades']]
        colors = ['green' if p > 0 else 'red' for p in profits]
        ax3.bar(range(len(profits)), profits, color=colors, alpha=0.7)
        ax3.axhline(y=0, color='black', linestyle='-', alpha=0.5)
        ax3.set_title('Распределение прибылей/убытков по сделкам')
        ax3.set_xlabel('Номер сделки')
        ax3.set_ylabel('Прибыль %')
        ax3.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('backtest_results.png', dpi=150, bbox_inches='tight')
        logger.info("📈 Графики сохранены в backtest_results.png")
        plt.show()


def load_data_from_csv(filepath: str) -> pd.DataFrame:
    """
    Загрузка данных из CSV файла
    
    Ожидаемый формат CSV:
    timestamp,open,high,low,close,volume
    2024-01-01 10:00:00,100.5,101.2,100.3,101.0,15000
    """
    try:
        data = pd.read_csv(filepath)
        data['timestamp'] = pd.to_datetime(data['timestamp'])
        data = data.sort_values('timestamp').reset_index(drop=True)
        logger.info(f"✅ Загружено {len(data)} свечей из {filepath}")
        return data
    except Exception as e:
        logger.error(f"❌ Ошибка загрузки данных: {e}")
        raise


def generate_sample_data(symbol: str = "VKCO", days: int = 30) -> pd.DataFrame:
    """
    Генерация тестовых данных (для демонстрации)
    В реальном проекте используйте данные от брокера
    """
    logger.info(f"🔧 Генерация тестовых данных для {symbol} за {days} дней")
    
    # Генерируем 15-минутные свечи
    candles_per_day = 24  # Примерно 24 свечи по 15 минут в торговую сессию
    total_candles = days * candles_per_day
    
    dates = pd.date_range(start='2024-01-01', periods=total_candles, freq='15min')
    
    # Генерируем реалистичные цены
    np.random.seed(42)
    base_price = 150.0
    returns = np.random.normal(0.0001, 0.005, total_candles)
    
    close_prices = [base_price]
    for r in returns[1:]:
        close_prices.append(close_prices[-1] * (1 + r))
    
    close_prices = np.array(close_prices)
    
    # Генерируем OHLCV
    data = []
    for i in range(total_candles):
        close = close_prices[i]
        high = close * (1 + abs(np.random.normal(0, 0.003)))
        low = close * (1 - abs(np.random.normal(0, 0.003)))
        open_price = close * (1 + np.random.normal(0, 0.002))
        volume = np.random.randint(10000, 50000)
        
        data.append({
            'timestamp': dates[i],
            'open': open_price,
            'high': high,
            'low': low,
            'close': close,
            'volume': volume
        })
    
    df = pd.DataFrame(data)
    logger.info(f"✅ Сгенерировано {len(df)} тестовых свечей")
    return df


def main():
    """
    Главная функция запуска бэктеста
    """
    logger.info("🚀 Запуск Trend Following Bot Backtest")
    
    # Конфигурация стратегии
    config = {
        'ADX_TREND_THRESHOLD': 25,
        'ADX_HYSTERESIS_CANDLES': 2,
        'VOLUME_SPIKE_FACTOR': 1.5,
        'MA_FAST_PERIOD': 9,
        'MA_SLOW_PERIOD': 21,
        'TREND_FILTER_MA_PERIOD': 100,
        'RSI_OVERBOUGHT': 70,
        'RSI_OVERSOLD': 30,
        'MIN_CANDLES_FOR_SIGNAL': 60,
        'COMMISSION_PERCENT': 0.14,
        'MAX_SLIPPAGE_PERCENT': 0.05
    }
    
    # Загрузка данных
    # Вариант 1: Из CSV файла
    # data = load_data_from_csv('VKCO_15min.csv')
    
    # Вариант 2: Генерация тестовых данных (для демонстрации)
    data = generate_sample_data(symbol="VKCO", days=30)
    
    # Создание и запуск стратегии
    strategy = TrendFollowingStrategy(config)
    stats = strategy.run_backtest(data)
    
    # Вывод результатов
    strategy.print_statistics(stats)
    
    # Визуализация
    strategy.plot_results(data, stats)
    
    # Сохранение результатов в CSV
    if stats['trades']:
        trades_df = pd.DataFrame(stats['trades'])
        trades_df.to_csv('backtest_trades.csv', index=False)
        logger.info("💾 Результаты сделок сохранены в backtest_trades.csv")
    
    logger.info("✅ Бэктест завершен")
    
    return stats


if __name__ == "__main__":
    stats = main()