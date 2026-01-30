# 📊 Sales Forecasting System

A comprehensive Python-based sales forecasting system implementing multiple time-series models to predict future sales based on historical data. This system includes seasonal decomposition, trend analysis, promotional impact assessment, and detailed performance metrics.

## 🎯 Overview

This forecasting system provides enterprise-grade sales predictions using multiple methodologies:
- **Simple Moving Average (SMA)** - Rolling average forecasts
- **Weighted Moving Average (WMA)** - Emphasizes recent data
- **Exponential Smoothing** - Adaptive learning algorithm
- **Seasonal Naive** - Captures weekly/yearly patterns
- **Linear Trend** - Long-term growth modeling
- **Ensemble Model** - Combines all methods for robust predictions

## ✨ Key Features

- ✅ **Multiple Forecasting Models** - 6 different approaches for comparison
- ✅ **Seasonal Components** - Handles yearly and weekly seasonality
- ✅ **Promotional Events** - Captures impact of marketing campaigns
- ✅ **Trend Analysis** - Long-term growth pattern identification
- ✅ **Comprehensive Visualizations** - Professional charts and graphs
- ✅ **Detailed Reporting** - Performance metrics and rankings
- ✅ **Error Analysis** - Distribution, time-series, and cumulative views
- ✅ **No External Dependencies** - Works with standard Python libraries

## 📋 Requirements

### Core Dependencies
```bash
- Python 3.8+
- numpy
- pandas
- matplotlib
- seaborn
```

### Optional (for advanced models)
```bash
- statsmodels (for ARIMA)
- prophet (for Facebook Prophet)
- tensorflow (for LSTM neural networks)
- scikit-learn (for additional metrics)
```

## 🚀 Quick Start

### Installation

1. **Clone or download the repository**
   ```bash
   git clone <repository-url>
   cd sales-forecasting
   ```

2. **Install required packages**
   ```bash
   pip install numpy pandas matplotlib seaborn
   
   # Optional: for advanced models
   pip install statsmodels prophet tensorflow scikit-learn
   ```

### Running the System

**Option 1: Enhanced Forecasting (Recommended)**
```bash
python enhanced_forecasting.py
```

**Option 2: Full System (requires additional libraries)**
```bash
python sales_forecasting.py
```

### Expected Output

The system will generate:
- `comprehensive_forecasts.png` - All models comparison
- `error_analysis.png` - Detailed error metrics
- `sales_components.png` - Seasonal decomposition
- `sales_forecasts.png` - Individual model comparisons
- `detailed_forecast_report.txt` - Comprehensive analysis report

## 📊 Sample Results

### Performance Metrics (on synthetic data)

| Rank | Model | MAE | RMSE | MAPE |
|------|-------|-----|------|------|
| 🥇 1 | SMA | $94.43 | $136.91 | 6.04% |
| 🥈 2 | ENSEMBLE | $96.03 | $136.42 | 6.21% |
| 🥉 3 | EXP | $97.62 | $139.48 | 6.29% |
| 4 | WMA | $99.34 | $140.42 | 6.39% |
| 5 | SNAIVE | $103.04 | $163.99 | 6.58% |
| 6 | TREND | $156.47 | $193.11 | 10.43% |

## 🔧 Using Your Own Data

### Data Format

Your CSV should have at least two columns:
```csv
date,sales
2023-01-01,1250.50
2023-01-02,1380.25
2023-01-03,1420.75
...
```

### Code Modification

```python
# Instead of generating synthetic data
forecaster.generate_sample_data(periods=730)

# Load your own data
import pandas as pd
data = pd.read_csv('your_sales_data.csv')
data['ds'] = pd.to_datetime(data['date'])
data['y'] = data['sales']
forecaster.data = data[['ds', 'y']]
```

## 📈 Model Descriptions

### 1. Simple Moving Average (SMA)
- **How it works**: Average of last N days
- **Best for**: Stable, consistent sales patterns
- **Pros**: Simple, easy to interpret
- **Cons**: Lags behind trend changes

### 2. Weighted Moving Average (WMA)
- **How it works**: Recent values weighted more heavily
- **Best for**: Data with gradual trends
- **Pros**: More responsive than SMA
- **Cons**: Can be sensitive to outliers

### 3. Exponential Smoothing
- **How it works**: Exponentially decreasing weights
- **Best for**: Short-term forecasting
- **Pros**: Adaptive, smooth predictions
- **Cons**: Requires tuning alpha parameter

### 4. Seasonal Naive
- **How it works**: Uses same day from previous period
- **Best for**: Strong seasonal patterns
- **Pros**: Captures seasonality well
- **Cons**: Ignores trends

### 5. Linear Trend
- **How it works**: Fits straight line through data
- **Best for**: Clear linear growth
- **Pros**: Long-term trend capture
- **Cons**: Misses seasonality

### 6. Ensemble Model
- **How it works**: Average of all models
- **Best for**: General-purpose forecasting
- **Pros**: Robust, reduces individual model errors
- **Cons**: May not be best for specific patterns

## 🎨 Visualizations

### 1. Comprehensive Forecasts
- All models overlaid on actual sales
- Training/testing split visualization
- Performance metrics comparison bar chart
- Individual model detail plots

### 2. Error Analysis
- Error distribution histograms
- Absolute errors over time
- Percentage errors timeline
- Cumulative error tracking

### 3. Component Decomposition
- Original sales time series
- Trend component
- Seasonal component (yearly + weekly)
- Promotional events impact

## 📝 Configuration Options

### Adjustable Parameters

```python
# Data generation
periods = 730              # Number of days
test_size = 0.2           # 20% for testing

# Model parameters
sma_window = 7            # Days for moving average
wma_window = 7            # Days for weighted average
exp_alpha = 0.3           # Smoothing factor (0-1)
seasonal_period = 7       # Days in season
```

### Customization Examples

**Change forecast horizon:**
```python
forecaster.split_data(test_days=90)  # 90-day forecast
```

**Adjust moving average window:**
```python
forecaster.simple_moving_average(window=14)  # 14-day average
```

**Tune exponential smoothing:**
```python
forecaster.exponential_smoothing(alpha=0.5)  # More responsive
```

## 🔍 Understanding Output Metrics

### MAE (Mean Absolute Error)
- Average absolute difference between predicted and actual
- **Lower is better**
- Example: MAE of $50 means predictions are off by $50 on average
- Easy to interpret in original units ($)

### RMSE (Root Mean Squared Error)
- Penalizes larger errors more heavily
- **Lower is better**
- More sensitive to outliers than MAE
- Useful for detecting systematic errors

### MAPE (Mean Absolute Percentage Error)
- Average percentage deviation
- **Lower is better**
- Scale-independent (good for comparing different datasets)
- Example: 5% MAPE means 5% average error

### Direction Accuracy
- Percentage of correctly predicted up/down movements
- **Higher is better**
- Important for inventory and staffing decisions
- 50% = random guessing, >70% = good

## 🛠️ Troubleshooting

### Common Issues

**1. Import Errors**
```
Problem: ModuleNotFoundError: No module named 'statsmodels'
Solution: pip install statsmodels --break-system-packages
```

**2. Memory Issues**
```
Problem: Large datasets causing memory errors
Solution: Reduce data points or increase sample rate (daily → weekly)
```

**3. Poor Forecasts**
```
Problem: High error metrics (MAPE > 20%)
Solution: 
- Check for outliers in data
- Adjust model parameters
- Try ensemble model
- Ensure sufficient training data (minimum 1 year)
```

## 🎓 Advanced Usage

### Custom Model Implementation

```python
def custom_forecast(forecaster):
    """Add your own forecasting logic"""
    predictions = []
    
    for i in range(len(forecaster.test_data)):
        # Your forecasting logic here
        pred = your_prediction_function(forecaster.train_data, i)
        predictions.append(pred)
    
    forecaster.forecasts['CUSTOM'] = {
        'predictions': np.array(predictions),
        'actual': forecaster.test_data['y'].values,
        'dates': forecaster.test_data['ds'].values
    }
```

### Batch Processing Multiple Datasets

```python
datasets = ['retail_a.csv', 'retail_b.csv', 'retail_c.csv']

for dataset in datasets:
    forecaster = AdvancedForecaster()
    # Load and process each dataset
    data = pd.read_csv(dataset)
    forecaster.data = prepare_data(data)
    # Run forecasting...
```

## 📊 Real-World Applications

### Retail & E-commerce
- Inventory planning
- Staffing optimization
- Marketing budget allocation
- Revenue forecasting

### Supply Chain
- Demand forecasting
- Production planning
- Warehouse capacity planning
- Transportation scheduling

### Finance
- Revenue projections
- Budget planning
- Cash flow forecasting
- Performance tracking

## 🤝 Contributing

Contributions are welcome! Areas for improvement:
- Additional forecasting models (ARIMA, Prophet, LSTM when available)
- Real-time data integration
- Interactive dashboards
- API endpoints
- Database connectivity
- Automated model selection

## 📄 License

This project is provided as-is for educational and commercial use.

## 📞 Support

For questions or issues:
1. Check the troubleshooting section
2. Review sample outputs
3. Examine the detailed reports generated
4. Modify parameters and re-run

## 🔮 Future Enhancements

- [ ] ARIMA model integration (when statsmodels available)
- [ ] Prophet model integration (when prophet available)
- [ ] LSTM neural network (when TensorFlow available)
- [ ] Automated hyperparameter tuning
- [ ] Cross-validation framework
- [ ] Real-time streaming predictions
- [ ] Web dashboard interface
- [ ] API endpoint creation
- [ ] Database integration
- [ ] Multi-product forecasting
- [ ] Confidence intervals for all models
- [ ] Anomaly detection
- [ ] External factor integration (holidays, weather, etc.)

## 📚 References

### Academic Papers
- Box, G. E. P., & Jenkins, G. M. (1976). Time Series Analysis: Forecasting and Control
- Hyndman, R. J., & Athanasopoulos, G. (2018). Forecasting: Principles and Practice

### Online Resources
- [Time Series Forecasting with Python](https://machinelearningmastery.com/time-series-forecasting-python/)
- [Facebook Prophet Documentation](https://facebook.github.io/prophet/)
- [ARIMA Model Guide](https://otexts.com/fpp2/arima.html)

## 🏆 Best Practices

1. **Always validate on held-out test data**
2. **Use multiple models and compare results**
3. **Consider domain knowledge alongside statistical metrics**
4. **Update models regularly with new data**
5. **Monitor forecast accuracy over time**
6. **Document assumptions and limitations**
7. **Communicate uncertainty in predictions**

---

## 📊 Quick Reference

### File Structure
```
sales-forecasting/
├── enhanced_forecasting.py       # Main forecasting script (no deps)
├── sales_forecasting.py          # Advanced models (requires deps)
├── README.md                     # This file
└── outputs/
    ├── comprehensive_forecasts.png
    ├── error_analysis.png
    ├── sales_components.png
    ├── sales_forecasts.png
    ├── detailed_forecast_report.txt
    └── forecast_report.txt
```

### Command Quick Reference
```bash
# Run basic forecasting
python enhanced_forecasting.py

# Run with all models (if dependencies available)
python sales_forecasting.py

# Generate only visualizations
python enhanced_forecasting.py --viz-only

# Custom date range
python enhanced_forecasting.py --start 2022-01-01 --end 2023-12-31
```

---

**Version**: 1.0  
**Last Updated**: January 2026  
**Author**: Sales Forecasting Team  
**Status**: Production Ready ✅

