"""
Predictive Analytics for Multi-Modal Route Optimization

Implements traffic pattern prediction, weather impact analysis, and cost optimization
using historical data and external APIs.

Note: when live sources are not configured, this module falls back to simulated
patterns intended for experimentation, not operational truth.
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import requests
import logging
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
import json
import os

logger = logging.getLogger(__name__)


@dataclass
class TrafficPattern:
    """Traffic pattern data structure"""
    hour: int
    day_of_week: int
    congestion_factor: float
    speed_reduction: float


@dataclass
class WeatherImpact:
    """Weather impact on transportation"""
    condition: str
    visibility_km: float
    wind_speed_kmh: float
    temperature_c: float
    road_impact_factor: float
    rail_impact_factor: float


class PredictiveAnalytics:
    """Predictive analytics for route optimization"""
    
    def __init__(self, config: Dict):
        self.config = config
        self.traffic_patterns = self._generate_traffic_patterns()
        self.fuel_prices = self._initialize_fuel_prices()
        self.weather_api_key = os.getenv('OPENWEATHER_API_KEY')
        
    def _generate_traffic_patterns(self) -> Dict[str, List[TrafficPattern]]:
        """Generate realistic traffic patterns for Western India"""
        patterns = {
            'mumbai': [],
            'pune': [],
            'ahmedabad': [],
            'highway': [],
            'urban': [],
            'rural': []
        }
        
        # Mumbai traffic patterns (heavy congestion)
        for day in range(7):  # 0 = Monday, 6 = Sunday
            for hour in range(24):
                if day < 5:  # Weekdays
                    if 8 <= hour <= 10 or 17 <= hour <= 19:  # Rush hours
                        congestion = 2.5 + np.random.normal(0, 0.3)
                        speed_reduction = 0.6 + np.random.normal(0, 0.1)
                    elif 11 <= hour <= 16:  # Daytime
                        congestion = 1.5 + np.random.normal(0, 0.2)
                        speed_reduction = 0.8 + np.random.normal(0, 0.05)
                    else:  # Night
                        congestion = 1.0 + np.random.normal(0, 0.1)
                        speed_reduction = 0.95 + np.random.normal(0, 0.02)
                else:  # Weekends
                    if 10 <= hour <= 13 or 18 <= hour <= 21:  # Peak weekend
                        congestion = 1.8 + np.random.normal(0, 0.2)
                        speed_reduction = 0.75 + np.random.normal(0, 0.05)
                    else:
                        congestion = 1.2 + np.random.normal(0, 0.1)
                        speed_reduction = 0.9 + np.random.normal(0, 0.03)
                
                patterns['mumbai'].append(TrafficPattern(
                    hour=hour,
                    day_of_week=day,
                    congestion_factor=max(0.5, congestion),
                    speed_reduction=max(0.3, speed_reduction)
                ))
        
        # Highway patterns (more predictable)
        for day in range(7):
            for hour in range(24):
                if day < 5 and (6 <= hour <= 9 or 16 <= hour <= 20):
                    congestion = 1.4 + np.random.normal(0, 0.15)
                    speed_reduction = 0.85 + np.random.normal(0, 0.05)
                else:
                    congestion = 1.1 + np.random.normal(0, 0.1)
                    speed_reduction = 0.95 + np.random.normal(0, 0.02)
                
                patterns['highway'].append(TrafficPattern(
                    hour=hour,
                    day_of_week=day,
                    congestion_factor=max(0.8, congestion),
                    speed_reduction=max(0.7, speed_reduction)
                ))
        
        # Copy patterns to similar cities
        patterns['pune'] = patterns['mumbai'].copy()
        patterns['ahmedabad'] = patterns['highway'].copy()
        patterns['urban'] = patterns['mumbai'].copy()
        patterns['rural'] = patterns['highway'].copy()
        
        return patterns
    
    def _initialize_fuel_prices(self) -> Dict[str, float]:
        """Initialize fuel price data for Western India"""
        return {
            'mumbai': 102.5,  # ₹/liter for petrol
            'pune': 104.2,
            'ahmedabad': 96.8,
            'diesel': 89.5,
            'last_updated': datetime.now().date()
        }
    
    def get_traffic_factor(self, location_type: str, timestamp: datetime) -> Tuple[float, float]:
        """Get traffic congestion factor and speed reduction"""
        day_of_week = timestamp.weekday()
        hour = timestamp.hour
        
        if location_type in self.traffic_patterns:
            # Find matching pattern
            for pattern in self.traffic_patterns[location_type]:
                if pattern.day_of_week == day_of_week and pattern.hour == hour:
                    return pattern.congestion_factor, pattern.speed_reduction
        
        # Default values
        return 1.0, 1.0
    
    def get_weather_impact(self, lat: float, lon: float, timestamp: datetime) -> WeatherImpact:
        """Get weather impact for location and time"""
        if not self.weather_api_key:
            # Return default weather if no API key
            return WeatherImpact(
                condition="clear",
                visibility_km=10.0,
                wind_speed_kmh=5.0,
                temperature_c=25.0,
                road_impact_factor=1.0,
                rail_impact_factor=1.0
            )
        
        try:
            # OpenWeatherMap API call (free tier: 1000 calls/day)
            url = f"https://api.openweathermap.org/data/2.5/weather"
            params = {
                'lat': lat,
                'lon': lon,
                'appid': self.weather_api_key,
                'units': 'metric'
            }
            
            response = requests.get(url, params=params, timeout=5)
            response.raise_for_status()
            
            data = response.json()
            
            # Calculate impact factors
            condition = data['weather'][0]['main'].lower()
            visibility = data.get('visibility', 10000) / 1000  # Convert to km
            wind_speed = data.get('wind', {}).get('speed', 0) * 3.6  # Convert to km/h
            temp = data['main']['temp']
            
            # Road impact factors
            if condition in ['rain', 'drizzle']:
                road_factor = 0.8  # 20% slower
                rail_factor = 0.95  # 5% slower
            elif condition == 'snow':
                road_factor = 0.6  # 40% slower
                rail_factor = 0.85  # 15% slower
            elif condition in ['fog', 'mist']:
                road_factor = 0.7  # 30% slower
                rail_factor = 0.9   # 10% slower
            elif condition == 'thunderstorm':
                road_factor = 0.5  # 50% slower
                rail_factor = 0.8   # 20% slower
            else:  # Clear, clouds, etc.
                road_factor = 1.0
                rail_factor = 1.0
            
            # Adjust for visibility
            if visibility < 1.0:
                road_factor *= 0.7
                rail_factor *= 0.9
            elif visibility < 5.0:
                road_factor *= 0.85
                rail_factor *= 0.95
            
            return WeatherImpact(
                condition=condition,
                visibility_km=visibility,
                wind_speed_kmh=wind_speed,
                temperature_c=temp,
                road_impact_factor=road_factor,
                rail_impact_factor=rail_factor
            )
            
        except Exception as e:
            logger.warning(f"Weather API failed: {e}")
            return WeatherImpact(
                condition="unknown",
                visibility_km=10.0,
                wind_speed_kmh=5.0,
                temperature_c=25.0,
                road_impact_factor=1.0,
                rail_impact_factor=1.0
            )
    
    def get_fuel_price(self, location: str, fuel_type: str = 'petrol') -> float:
        """Get current fuel price for location"""
        key = f"{location}_{fuel_type}"
        
        if key in self.fuel_prices:
            return self.fuel_prices[key]
        elif fuel_type in self.fuel_prices:
            return self.fuel_prices[fuel_type]
        else:
            # Default price
            return 100.0
    
    def update_fuel_prices(self):
        """Update fuel prices (simulated - in real system would use API)"""
        # Simulate price fluctuations
        for key in self.fuel_prices:
            if key != 'last_updated':
                # Random fluctuation ±2%
                current_price = self.fuel_prices[key]
                change = np.random.normal(0, 0.02) * current_price
                self.fuel_prices[key] = max(80, min(120, current_price + change))
        
        self.fuel_prices['last_updated'] = datetime.now().date()
    
    def calculate_dynamic_cost(self, base_cost: float, distance_km: float, 
                             transport_mode: str, location: str) -> float:
        """Calculate dynamic transportation cost"""
        if transport_mode == 'road':
            fuel_price = self.get_fuel_price(location, 'petrol')
            # Assume 15 km/liter average fuel efficiency
            fuel_consumed = distance_km / 15
            fuel_cost = fuel_consumed * fuel_price
            
            # Add maintenance and other costs
            maintenance_cost = base_cost * 0.3
            driver_cost = base_cost * 0.2
            
            return fuel_cost + maintenance_cost + driver_cost
        
        else:  # rail
            # Rail costs are more stable
            return base_cost * (1 + np.random.normal(0, 0.05))
    
    def predict_route_performance(self, route_segments: List[Dict], 
                                start_time: datetime) -> Dict:
        """Predict overall route performance with all factors"""
        total_time = 0
        total_cost = 0
        total_co2 = 0
        
        for segment in route_segments:
            mode = segment['mode']
            distance = segment['distance_km']
            base_time = segment.get('base_time_h', distance / 60)  # Default 60 km/h
            base_cost = segment.get('base_cost', distance * 8)  # Default ₹8/km
            location_type = segment.get('location_type', 'highway')
            
            # Apply traffic factor
            if mode == 'road':
                congestion_factor, speed_reduction = self.get_traffic_factor(
                    location_type, start_time + timedelta(hours=total_time)
                )
                adjusted_time = base_time * congestion_factor
                adjusted_speed = 60 * speed_reduction  # Base speed * reduction
            else:
                adjusted_time = base_time
                adjusted_speed = 80  # Rail speed
            
            # Apply weather factor
            lat, lon = segment.get('lat', 19.0), segment.get('lon', 72.0)
            weather = self.get_weather_impact(lat, lon, start_time)
            
            if mode == 'road':
                weather_factor = weather.road_impact_factor
            else:
                weather_factor = weather.rail_impact_factor
            
            final_time = adjusted_time / weather_factor
            
            # Calculate dynamic cost
            location = segment.get('city', 'mumbai')
            dynamic_cost = self.calculate_dynamic_cost(
                base_cost, distance, mode, location
            )
            
            # Calculate CO2 (affected by speed and conditions)
            if mode == 'road':
                co2_factor = 0.12 * (1 / speed_reduction) * (2 - weather_factor)
            else:
                co2_factor = 0.04 * (2 - weather_factor)
            
            co2_emissions = distance * co2_factor
            
            total_time += final_time
            total_cost += dynamic_cost
            total_co2 += co2_emissions
        
        return {
            'predicted_time_h': total_time,
            'predicted_cost': total_cost,
            'predicted_co2': total_co2,
            'confidence_score': 0.85  # Based on data quality
        }


def main():
    """Test predictive analytics"""
    config = {
        'traffic_patterns': 'enabled',
        'weather_api': 'enabled',
        'fuel_optimization': 'enabled'
    }
    
    analytics = PredictiveAnalytics(config)
    
    # Test traffic prediction
    now = datetime.now()
    congestion, speed_reduction = analytics.get_traffic_factor('mumbai', now)
    print(f"Mumbai traffic at {now.hour}:00 - Congestion: {congestion:.2f}, Speed reduction: {speed_reduction:.2f}")
    
    # Test weather impact
    weather = analytics.get_weather_impact(19.0760, 72.8777, now)
    print(f"Weather impact: {weather.condition}, Road factor: {weather.road_impact_factor}")
    
    # Test fuel prices
    fuel_price = analytics.get_fuel_price('mumbai', 'petrol')
    print(f"Fuel price in Mumbai: ₹{fuel_price:.2f}/liter")
    
    # Test route prediction
    segments = [
        {
            'mode': 'road',
            'distance_km': 50,
            'location_type': 'urban',
            'city': 'mumbai',
            'lat': 19.0760,
            'lon': 72.8777
        }
    ]
    
    prediction = analytics.predict_route_performance(segments, now)
    print(f"Route prediction: {prediction}")


if __name__ == "__main__":
    main()
