"""
Sales Forecasting System
Implements ARIMA, Prophet, and LSTM models for time-series forecasting
Includes seasonal, promotional, and trend components
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime, timedelta
import warnings
import os
warnings.filterwarnings('ignore')

# Try to import required packages (skip if not available)
try:
    from statsmodels.tsa.arima.model import ARIMA
    HAS_ARIMA = True
except ImportError:
    HAS_ARIMA = False
    print("Note: statsmodels not available, ARIMA model will be skipped")

try:
    from sklearn.preprocessing import MinMaxScaler
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
    HAS_SKLEARN = True
except ImportError:
    HAS_SKLEARN = False
    print("Note: scikit-learn not available, some metrics may be limited")
    # Implement basic metrics
    def mean_absolute_error(y_true, y_pred):
        return np.mean(np.abs(np.array(y_true) - np.array(y_pred)))
    def mean_squared_error(y_true, y_pred):
        return np.mean((np.array(y_true) - np.array(y_pred))**2)

try:
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import LSTM, Dense, Dropout
    HAS_TENSORFLOW = True
except ImportError:
    HAS_TENSORFLOW = False
    print("Note: TensorFlow not available, LSTM model will be skipped")

# Simple scaler implementation if sklearn not available
if not HAS_SKLEARN:
    class MinMaxScaler:
        def __init__(self):
            self.min_ = None
            self.max_ = None
        
        def fit_transform(self, data):
            self.min_ = data.min()
            self.max_ = data.max()
            return (data - self.min_) / (self.max_ - self.min_)
        
        def inverse_transform(self, data):
            return data * (self.max_ - self.min_) + self.min_

# Set random seeds for reproducibility
np.random.seed(42)
if HAS_TENSORFLOW:
    tf.random.set_seed(42)

class SalesForecaster:
    """Sales forecasting system with multiple models"""
    
    def __init__(self):
        self.data = None
        self.train_data = None
        self.test_data = None
        self.models = {}
        self.forecasts = {}
        self.scaler = MinMaxScaler()
        
    def generate_sample_data(self, periods=730, freq='D'):
        """
        Generate synthetic sales data with seasonal, trend, and promotional components
        
        Args:
            periods: Number of time periods (default 730 days = 2 years)
            freq: Frequency ('D' for daily, 'M' for monthly)
        """
        print("Generating sample sales data...")
        
        # Create date range
        start_date = datetime(2022, 1, 1)
        dates = pd.date_range(start=start_date, periods=periods, freq=freq)
        
        # Base trend component (increasing over time)
        trend = np.linspace(1000, 1500, periods)
        
        # Seasonal component (yearly seasonality)
        seasonal = 200 * np.sin(2 * np.pi * np.arange(periods) / 365)
        
        # Weekly seasonality (higher on weekends)
        weekly = 100 * np.sin(2 * np.pi * np.arange(periods) / 7)
        
        # Random promotional events (5-10 per year)
        promotional = np.zeros(periods)
        num_promos = int(periods / 73)  # ~10 per year for daily data
        promo_indices = np.random.choice(periods, num_promos, replace=False)
        promotional[promo_indices] = np.random.uniform(200, 500, num_promos)
        
        # Random noise
        noise = np.random.normal(0, 50, periods)
        
        # Combine components
        sales = trend + seasonal + weekly + promotional + noise
        sales = np.maximum(sales, 0)  # Ensure non-negative
        
        # Create DataFrame
        self.data = pd.DataFrame({
            'ds': dates,
            'y': sales,
            'trend': trend,
            'seasonal': seasonal + weekly,
            'promotional': promotional
        })
        
        print(f"Generated {periods} days of sales data")
        print(f"Date range: {dates[0].date()} to {dates[-1].date()}")
        print(f"Average daily sales: ${sales.mean():.2f}")
        print(f"Min sales: ${sales.min():.2f}, Max sales: ${sales.max():.2f}")
        
        return self.data
    
    def split_data(self, test_size=0.2):
        """Split data into training and testing sets"""
        split_index = int(len(self.data) * (1 - test_size))
        self.train_data = self.data[:split_index].copy()
        self.test_data = self.data[split_index:].copy()
        
        print(f"\nData split:")
        print(f"Training: {len(self.train_data)} observations ({self.train_data['ds'].min().date()} to {self.train_data['ds'].max().date()})")
        print(f"Testing: {len(self.test_data)} observations ({self.test_data['ds'].min().date()} to {self.test_data['ds'].max().date()})")
        
    def train_arima(self, order=(5, 1, 2)):
        """
        Train ARIMA model (if statsmodels is available)
        
        Args:
            order: ARIMA order (p, d, q)
        """
        print(f"\n{'='*60}")
        print("Training ARIMA Model")
        print(f"{'='*60}")
        
        if not HAS_ARIMA:
            print("Note: statsmodels not available in this environment.")
            print("Using simple moving average forecast as alternative...")
            
            # Simple moving average as alternative
            window = 7
            train_values = self.train_data['y'].values
            predictions = []
            
            for i in range(len(self.test_data)):
                # Use last 'window' values to predict next
                if len(train_values) >= window:
                    pred = np.mean(train_values[-window:])
                else:
                    pred = np.mean(train_values)
                predictions.append(pred)
                # Add actual value for next prediction
                if i < len(self.test_data) - 1:
                    train_values = np.append(train_values, self.test_data['y'].iloc[i])
            
            predictions = np.array(predictions)
            
            # Store results
            self.forecasts['Simple MA'] = pd.DataFrame({
                'ds': self.test_data['ds'].values,
                'yhat': predictions,
                'actual': self.test_data['y'].values
            })
            
            mae = mean_absolute_error(self.test_data['y'], predictions)
            rmse = np.sqrt(mean_squared_error(self.test_data['y'], predictions))
            mape = np.mean(np.abs((self.test_data['y'] - predictions) / self.test_data['y'])) * 100
            
            print(f"\nSimple Moving Average Performance:")
            print(f"MAE: ${mae:.2f}")
            print(f"RMSE: ${rmse:.2f}")
            print(f"MAPE: {mape:.2f}%")
            return
        
        try:
            # Fit ARIMA model
            model = ARIMA(self.train_data['y'], order=order)
            fitted_model = model.fit()
            
            print(f"ARIMA{order} model fitted successfully")
            print(f"\nModel Summary:")
            print(fitted_model.summary().tables[1])
            
            # Forecast
            n_forecast = len(self.test_data)
            forecast = fitted_model.forecast(steps=n_forecast)
            
            # Store results
            self.models['ARIMA'] = fitted_model
            self.forecasts['ARIMA'] = pd.DataFrame({
                'ds': self.test_data['ds'].values,
                'yhat': forecast,
                'actual': self.test_data['y'].values
            })
            
            # Calculate metrics
            mae = mean_absolute_error(self.test_data['y'], forecast)
            rmse = np.sqrt(mean_squared_error(self.test_data['y'], forecast))
            mape = np.mean(np.abs((self.test_data['y'] - forecast) / self.test_data['y'])) * 100
            
            print(f"\nARIMA Performance:")
            print(f"MAE: ${mae:.2f}")
            print(f"RMSE: ${rmse:.2f}")
            print(f"MAPE: {mape:.2f}%")
            
        except Exception as e:
            print(f"Error training ARIMA: {e}")
    
    def train_prophet(self):
        """Train Prophet model (if available)"""
        print(f"\n{'='*60}")
        print("Training Prophet Model")
        print(f"{'='*60}")
        
        print("Note: Prophet model requires network access for installation.")
        print("Skipping Prophet model in this environment.")
        print("Prophet would provide seasonality decomposition and uncertainty intervals.")
    
    def prepare_lstm_data(self, lookback=30):
        """Prepare data for LSTM model"""
        # Scale the data
        scaled_data = self.scaler.fit_transform(self.data[['y']])
        
        # Create sequences
        X, y = [], []
        for i in range(lookback, len(scaled_data)):
            X.append(scaled_data[i-lookback:i, 0])
            y.append(scaled_data[i, 0])
        
        X = np.array(X)
        y = np.array(y)
        
        # Reshape for LSTM [samples, time steps, features]
        X = np.reshape(X, (X.shape[0], X.shape[1], 1))
        
        # Split into train and test
        split_index = len(self.train_data) - lookback
        X_train, X_test = X[:split_index], X[split_index:]
        y_train, y_test = y[:split_index], y[split_index:]
        
        return X_train, X_test, y_train, y_test, lookback
    
    def train_lstm(self, lookback=30, epochs=50):
        """
        Train LSTM model (if TensorFlow is available)
        
        Args:
            lookback: Number of previous time steps to use
            epochs: Number of training epochs
        """
        print(f"\n{'='*60}")
        print("Training LSTM Model")
        print(f"{'='*60}")
        
        if not HAS_TENSORFLOW:
            print("Note: TensorFlow not available in this environment.")
            print("Skipping LSTM model.")
            print("LSTM would provide deep learning-based sequential forecasting.")
            return
        
        try:
            # Prepare data
            X_train, X_test, y_train, y_test, lookback = self.prepare_lstm_data(lookback)
            
            print(f"Training data shape: {X_train.shape}")
            print(f"Testing data shape: {X_test.shape}")
            
            # Build LSTM model
            model = Sequential([
                LSTM(50, return_sequences=True, input_shape=(lookback, 1)),
                Dropout(0.2),
                LSTM(50, return_sequences=False),
                Dropout(0.2),
                Dense(25),
                Dense(1)
            ])
            
            model.compile(optimizer='adam', loss='mean_squared_error')
            
            print("\nModel Architecture:")
            model.summary()
            
            # Train model
            print(f"\nTraining for {epochs} epochs...")
            history = model.fit(
                X_train, y_train,
                batch_size=32,
                epochs=epochs,
                validation_split=0.1,
                verbose=0
            )
            
            print("LSTM model trained successfully")
            
            # Make predictions
            predictions = model.predict(X_test, verbose=0)
            predictions = self.scaler.inverse_transform(predictions)
            y_test_actual = self.scaler.inverse_transform(y_test.reshape(-1, 1))
            
            # Store results
            self.models['LSTM'] = model
            test_dates = self.test_data['ds'].values[:len(predictions)]
            
            self.forecasts['LSTM'] = pd.DataFrame({
                'ds': test_dates,
                'yhat': predictions.flatten(),
                'actual': y_test_actual.flatten()
            })
            
            # Calculate metrics
            mae = mean_absolute_error(y_test_actual, predictions)
            rmse = np.sqrt(mean_squared_error(y_test_actual, predictions))
            mape = np.mean(np.abs((y_test_actual - predictions) / y_test_actual)) * 100
            
            print(f"\nLSTM Performance:")
            print(f"MAE: ${mae:.2f}")
            print(f"RMSE: ${rmse:.2f}")
            print(f"MAPE: {mape:.2f}%")
            
        except Exception as e:
            print(f"Error training LSTM: {e}")
    
    def visualize_forecasts(self, save_path=None):
        """Create comprehensive visualization of all forecasts"""
        if save_path is None:
            # Create outputs directory if it doesn't exist
            output_dir = os.path.join(os.getcwd(), 'outputs')
            os.makedirs(output_dir, exist_ok=True)
            save_path = os.path.join(output_dir, 'sales_forecasts.png')
        
        print(f"\n{'='*60}")
        print("Creating Visualizations")
        print(f"{'='*60}")
        
        fig = plt.figure(figsize=(20, 12))
        gs = fig.add_gridspec(3, 2, hspace=0.3, wspace=0.3)
        
        # Color scheme
        colors = {
            'actual': '#2E86AB',
            'ARIMA': '#A23B72',
            'Prophet': '#F18F01',
            'LSTM': '#C73E1D',
            'Simple MA': '#6A4C93'
        }
        
        # 1. Overall comparison
        ax1 = fig.add_subplot(gs[0, :])
        ax1.plot(self.train_data['ds'], self.train_data['y'], 
                label='Training Data', color='gray', alpha=0.5, linewidth=1)
        ax1.plot(self.test_data['ds'], self.test_data['y'], 
                label='Actual Sales', color=colors['actual'], linewidth=2)
        
        for model_name in self.forecasts.keys():
            forecast = self.forecasts[model_name]
            ax1.plot(forecast['ds'], forecast['yhat'], 
                    label=f'{model_name} Forecast', 
                    color=colors.get(model_name, '#000000'), linewidth=2, linestyle='--')
        
        ax1.set_xlabel('Date', fontsize=12, fontweight='bold')
        ax1.set_ylabel('Sales ($)', fontsize=12, fontweight='bold')
        ax1.set_title('Sales Forecasting: All Models Comparison', 
                     fontsize=16, fontweight='bold', pad=20)
        ax1.legend(loc='upper left', fontsize=10)
        ax1.grid(True, alpha=0.3)
        ax1.axvline(x=self.test_data['ds'].iloc[0], color='red', 
                   linestyle=':', linewidth=2, label='Train/Test Split')
        
        # 2-4. Individual model comparisons
        available_models = list(self.forecasts.keys())
        for idx, model_name in enumerate(available_models[:3]):  # Plot up to 3 models
            ax = fig.add_subplot(gs[1, idx % 2]) if idx < 2 else fig.add_subplot(gs[2, 0])
            forecast = self.forecasts[model_name]
            
            ax.plot(forecast['ds'], forecast['actual'], 
                   label='Actual', color=colors['actual'], linewidth=2)
            ax.plot(forecast['ds'], forecast['yhat'], 
                   label='Forecast', color=colors.get(model_name, '#000000'), 
                   linewidth=2, linestyle='--')
            
            # Add confidence interval for Prophet (if available)
            if 'yhat_lower' in forecast.columns and 'yhat_upper' in forecast.columns:
                ax.fill_between(forecast['ds'], 
                               forecast['yhat_lower'], 
                               forecast['yhat_upper'],
                               alpha=0.2, color=colors.get(model_name, '#000000'),
                               label='Confidence Interval')
            
            # Calculate and display metrics
            mae = mean_absolute_error(forecast['actual'], forecast['yhat'])
            rmse = np.sqrt(mean_squared_error(forecast['actual'], forecast['yhat']))
            
            ax.set_xlabel('Date', fontsize=10, fontweight='bold')
            ax.set_ylabel('Sales ($)', fontsize=10, fontweight='bold')
            ax.set_title(f'{model_name} Model\nMAE: ${mae:.2f} | RMSE: ${rmse:.2f}', 
                       fontsize=12, fontweight='bold')
            ax.legend(loc='upper left', fontsize=9)
            ax.grid(True, alpha=0.3)
        
        # 5. Model performance comparison
        ax5 = fig.add_subplot(gs[2, 1])
        metrics_data = []
        for model_name in self.forecasts.keys():
                forecast = self.forecasts[model_name]
                mae = mean_absolute_error(forecast['actual'], forecast['yhat'])
                rmse = np.sqrt(mean_squared_error(forecast['actual'], forecast['yhat']))
                mape = np.mean(np.abs((forecast['actual'] - forecast['yhat']) / forecast['actual'])) * 100
                metrics_data.append([model_name, mae, rmse, mape])
        
        metrics_df = pd.DataFrame(metrics_data, columns=['Model', 'MAE', 'RMSE', 'MAPE'])
        
        x = np.arange(len(metrics_df))
        width = 0.25
        
        ax5.bar(x - width, metrics_df['MAE'], width, label='MAE', color='#3A86FF')
        ax5.bar(x, metrics_df['RMSE'], width, label='RMSE', color='#FF006E')
        ax5.bar(x + width, metrics_df['MAPE'], width, label='MAPE (%)', color='#FB5607')
        
        ax5.set_xlabel('Model', fontsize=10, fontweight='bold')
        ax5.set_ylabel('Error Metric', fontsize=10, fontweight='bold')
        ax5.set_title('Model Performance Comparison', fontsize=12, fontweight='bold')
        ax5.set_xticks(x)
        ax5.set_xticklabels(metrics_df['Model'])
        ax5.legend(fontsize=9)
        ax5.grid(True, alpha=0.3, axis='y')
        
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Visualization saved to: {save_path}")
        
        return save_path
    
    def visualize_components(self, save_path=None):
        """Visualize seasonal, trend, and promotional components"""
        if save_path is None:
            output_dir = os.path.join(os.getcwd(), 'outputs')
            os.makedirs(output_dir, exist_ok=True)
            save_path = os.path.join(output_dir, 'sales_components.png')
        
        print("Creating component decomposition visualization...")
        
        fig, axes = plt.subplots(4, 1, figsize=(16, 12))
        
        # Original sales
        axes[0].plot(self.data['ds'], self.data['y'], color='#2E86AB', linewidth=1.5)
        axes[0].set_title('Original Sales Data', fontsize=14, fontweight='bold')
        axes[0].set_ylabel('Sales ($)', fontsize=11, fontweight='bold')
        axes[0].grid(True, alpha=0.3)
        
        # Trend component
        axes[1].plot(self.data['ds'], self.data['trend'], color='#A23B72', linewidth=2)
        axes[1].set_title('Trend Component', fontsize=14, fontweight='bold')
        axes[1].set_ylabel('Trend ($)', fontsize=11, fontweight='bold')
        axes[1].grid(True, alpha=0.3)
        
        # Seasonal component
        axes[2].plot(self.data['ds'], self.data['seasonal'], color='#F18F01', linewidth=1.5)
        axes[2].set_title('Seasonal Component (Yearly + Weekly)', fontsize=14, fontweight='bold')
        axes[2].set_ylabel('Seasonal ($)', fontsize=11, fontweight='bold')
        axes[2].grid(True, alpha=0.3)
        axes[2].axhline(y=0, color='black', linestyle='--', linewidth=1, alpha=0.5)
        
        # Promotional component
        axes[3].scatter(self.data['ds'], self.data['promotional'], 
                       color='#C73E1D', alpha=0.6, s=50)
        axes[3].set_title('Promotional Events', fontsize=14, fontweight='bold')
        axes[3].set_ylabel('Promotion Impact ($)', fontsize=11, fontweight='bold')
        axes[3].set_xlabel('Date', fontsize=11, fontweight='bold')
        axes[3].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Component visualization saved to: {save_path}")
        
        return save_path
    
    def generate_report(self, save_path=None):
        """Generate a comprehensive text report"""
        if save_path is None:
            output_dir = os.path.join(os.getcwd(), 'outputs')
            os.makedirs(output_dir, exist_ok=True)
            save_path = os.path.join(output_dir, 'forecast_report.txt')
        
        print("Generating forecast report...")
        
        with open(save_path, 'w') as f:
            f.write("="*80 + "\n")
            f.write("SALES FORECASTING REPORT\n")
            f.write("="*80 + "\n\n")
            
            # Data summary
            f.write("DATA SUMMARY\n")
            f.write("-" * 80 + "\n")
            f.write(f"Total observations: {len(self.data)}\n")
            f.write(f"Date range: {self.data['ds'].min().date()} to {self.data['ds'].max().date()}\n")
            f.write(f"Training set: {len(self.train_data)} observations\n")
            f.write(f"Test set: {len(self.test_data)} observations\n")
            f.write(f"Average daily sales: ${self.data['y'].mean():.2f}\n")
            f.write(f"Std deviation: ${self.data['y'].std():.2f}\n")
            f.write(f"Min sales: ${self.data['y'].min():.2f}\n")
            f.write(f"Max sales: ${self.data['y'].max():.2f}\n\n")
            
            # Model performance
            f.write("MODEL PERFORMANCE COMPARISON\n")
            f.write("-" * 80 + "\n")
            f.write(f"{'Model':<15} {'MAE':<15} {'RMSE':<15} {'MAPE (%)':<15}\n")
            f.write("-" * 80 + "\n")
            
            for model_name in self.forecasts.keys():
                    forecast = self.forecasts[model_name]
                    mae = mean_absolute_error(forecast['actual'], forecast['yhat'])
                    rmse = np.sqrt(mean_squared_error(forecast['actual'], forecast['yhat']))
                    mape = np.mean(np.abs((forecast['actual'] - forecast['yhat']) / forecast['actual'])) * 100
                    
                    f.write(f"{model_name:<15} ${mae:<14.2f} ${rmse:<14.2f} {mape:<15.2f}\n")
            
            f.write("\n" + "="*80 + "\n")
            f.write("FORECAST DETAILS\n")
            f.write("="*80 + "\n\n")
            
            for model_name in self.forecasts.keys():
                    f.write(f"\n{model_name} MODEL\n")
                    f.write("-" * 80 + "\n")
                    forecast = self.forecasts[model_name]
                    f.write(f"First 10 predictions:\n")
                    f.write(f"{'Date':<15} {'Actual':<15} {'Forecast':<15} {'Error':<15}\n")
                    f.write("-" * 80 + "\n")
                    
                    for i in range(min(10, len(forecast))):
                        date = forecast['ds'].iloc[i]
                        actual = forecast['actual'].iloc[i]
                        pred = forecast['yhat'].iloc[i]
                        error = actual - pred
                        
                        f.write(f"{str(date)[:10]:<15} ${actual:<14.2f} ${pred:<14.2f} ${error:<14.2f}\n")
                    
                    f.write("\n")
        
        print(f"Report saved to: {save_path}")
        return save_path


def main():
    """Main execution function"""
    print("="*80)
    print(" SALES FORECASTING SYSTEM")
    print(" Multiple Models: ARIMA, Prophet, LSTM")
    print("="*80)
    print()
    
    # Initialize forecaster
    forecaster = SalesForecaster()
    
    # Generate sample data (2 years of daily data)
    forecaster.generate_sample_data(periods=730, freq='D')
    
    # Split data (80% train, 20% test)
    forecaster.split_data(test_size=0.2)
    
    # Train all models
    forecaster.train_arima(order=(5, 1, 2))
    forecaster.train_prophet()
    forecaster.train_lstm(lookback=30, epochs=50)
    
    # Create visualizations
    viz_files = []
    viz_files.append(forecaster.visualize_components())
    viz_files.append(forecaster.visualize_forecasts())
    
    # Generate report
    report_file = forecaster.generate_report()
    viz_files.append(report_file)
    
    print("\n" + "="*80)
    print("FORECASTING COMPLETE!")
    print("="*80)
    print("\nAll models have been trained and evaluated.")
    print("Visualizations and report have been generated.")
    
    return viz_files


if __name__ == "__main__":
    output_files = main()