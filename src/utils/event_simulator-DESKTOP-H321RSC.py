"""
Advanced Event Simulator for Multi-Modal Route Optimization

Simulates realistic transportation events including congestion, accidents,
weather disruptions, and maintenance activities.
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import random
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass, field
from enum import Enum
import logging

logger = logging.getLogger(__name__)


class EventType(Enum):
    """Types of transportation events"""
    TRAFFIC_CONGESTION = "traffic_congestion"
    ACCIDENT = "accident"
    ROAD_MAINTENANCE = "road_maintenance"
    RAIL_DELAY = "rail_delay"
    RAIL_MAINTENANCE = "rail_maintenance"
    WEATHER_DISRUPTION = "weather_disruption"
    FUEL_PRICE_CHANGE = "fuel_price_change"
    BRIDGE_CLOSURE = "bridge_closure"
    FESTIVAL_TRAFFIC = "festival_traffic"
    INDUSTRIAL_STRIKE = "industrial_strike"


class Severity(Enum):
    """Event severity levels"""
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


@dataclass
class TransportEvent:
    """Transportation event data structure"""
    event_id: str
    event_type: EventType
    severity: Severity
    location: str
    affected_nodes: List[int]
    start_time: datetime
    duration_hours: float
    impact_factors: Dict[str, float] = field(default_factory=dict)
    description: str = ""
    
    def is_active(self, current_time: datetime) -> bool:
        """Check if event is currently active"""
        end_time = self.start_time + timedelta(hours=self.duration_hours)
        return self.start_time <= current_time <= end_time
    
    def get_remaining_duration(self, current_time: datetime) -> float:
        """Get remaining duration in hours"""
        end_time = self.start_time + timedelta(hours=self.duration_hours)
        remaining = end_time - current_time
        return max(0, remaining.total_seconds() / 3600)


class EventSimulator:
    """Advanced event simulation system"""
    
    def __init__(self, config: Dict):
        self.config = config
        self.active_events = []
        self.event_history = []
        self.location_profiles = self._create_location_profiles()
        self.event_probabilities = self._initialize_event_probabilities()
        
    def _create_location_profiles(self) -> Dict[str, Dict]:
        """Create realistic location profiles for Western India"""
        return {
            'mumbai': {
                'population_density': 'very_high',
                'industrial_activity': 'high',
                'traffic_volume': 'very_high',
                'weather_vulnerability': 'medium',
                'major_roads': ['NH48', 'NH66', 'Eastern Express Highway'],
                'rail_lines': ['Central Railway', 'Western Railway'],
                'accident_probability': 0.15,
                'congestion_probability': 0.35
            },
            'pune': {
                'population_density': 'high',
                'industrial_activity': 'high',
                'traffic_volume': 'high',
                'weather_vulnerability': 'low',
                'major_roads': ['NH48', 'NH65', 'Mumbai-Pune Expressway'],
                'rail_lines': ['Central Railway'],
                'accident_probability': 0.12,
                'congestion_probability': 0.25
            },
            'ahmedabad': {
                'population_density': 'medium',
                'industrial_activity': 'very_high',
                'traffic_volume': 'medium',
                'weather_vulnerability': 'high',  # Heat waves
                'major_roads': ['NH48', 'NH64'],
                'rail_lines': ['Western Railway'],
                'accident_probability': 0.08,
                'congestion_probability': 0.15
            },
            'highway': {
                'population_density': 'low',
                'industrial_activity': 'medium',
                'traffic_volume': 'medium',
                'weather_vulnerability': 'medium',
                'accident_probability': 0.10,
                'congestion_probability': 0.20
            }
        }
    
    def _initialize_event_probabilities(self) -> Dict[EventType, float]:
        """Initialize base probabilities for different event types"""
        return {
            EventType.TRAFFIC_CONGESTION: 0.25,
            EventType.ACCIDENT: 0.08,
            EventType.ROAD_MAINTENANCE: 0.05,
            EventType.RAIL_DELAY: 0.12,
            EventType.RAIL_MAINTENANCE: 0.03,
            EventType.WEATHER_DISRUPTION: 0.15,
            EventType.FUEL_PRICE_CHANGE: 0.10,
            EventType.BRIDGE_CLOSURE: 0.02,
            EventType.FESTIVAL_TRAFFIC: 0.20,  # Seasonal
            EventType.INDUSTRIAL_STRIKE: 0.05
        }
    
    def generate_daily_events(self, date: datetime) -> List[TransportEvent]:
        """Generate realistic events for a given day"""
        events = []
        
        # Check for special conditions
        is_festival_season = self._is_festival_season(date)
        is_monsoon_season = self._is_monsoon_season(date)
        
        for location, profile in self.location_profiles.items():
            # Generate events based on location characteristics
            events.extend(self._generate_location_events(location, profile, date))
            
            # Special seasonal events
            if is_festival_season:
                events.extend(self._generate_festival_events(location, date))
            
            if is_monsoon_season:
                events.extend(self._generate_monsoon_events(location, date))
        
        # Generate random events
        events.extend(self._generate_random_events(date))
        
        # Filter and validate events
        valid_events = [e for e in events if self._validate_event(e)]
        
        logger.info(f"Generated {len(valid_events)} events for {date.date()}")
        return valid_events
    
    def _generate_location_events(self, location: str, profile: Dict, 
                                 date: datetime) -> List[TransportEvent]:
        """Generate location-specific events"""
        events = []
        
        # Traffic congestion (daily occurrence in major cities)
        if profile['traffic_volume'] in ['high', 'very_high']:
            if random.random() < profile['congestion_probability']:
                event = self._create_congestion_event(location, date)
                events.append(event)
        
        # Accidents (random but more likely in high traffic areas)
        if random.random() < profile['accident_probability']:
            event = self._create_accident_event(location, date)
            events.append(event)
        
        # Industrial strikes (more likely in industrial areas)
        if profile['industrial_activity'] == 'very_high':
            if random.random() < 0.05:  # 5% chance
                event = self._create_strike_event(location, date)
                events.append(event)

        # Rail delay / yard congestion events on active rail corridors.
        rail_activity = len(profile.get('rail_lines', []))
        if rail_activity > 0 and random.random() < min(0.18, 0.06 + 0.03 * rail_activity):
            events.append(self._create_rail_delay_event(location, date))
        
        return events
    
    def _create_congestion_event(self, location: str, date: datetime) -> TransportEvent:
        """Create a traffic congestion event"""
        # Peak hours: 8-10 AM and 5-7 PM
        hour = random.choice([8, 9, 17, 18, 19])
        
        severity = random.choices(
            [Severity.LOW, Severity.MEDIUM, Severity.HIGH, Severity.CRITICAL],
            weights=[0.4, 0.3, 0.2, 0.1]
        )[0]
        
        duration = {
            Severity.LOW: random.uniform(1, 2),
            Severity.MEDIUM: random.uniform(2, 4),
            Severity.HIGH: random.uniform(3, 6),
            Severity.CRITICAL: random.uniform(4, 8)
        }[severity]
        
        impact_factors = {
            'speed_reduction': {
                Severity.LOW: 0.8,
                Severity.MEDIUM: 0.6,
                Severity.HIGH: 0.4,
                Severity.CRITICAL: 0.2
            }[severity],
            'cost_increase': 1.2 + (duration * 0.1)
        }
        
        return TransportEvent(
            event_id=f"congestion_{location}_{date.strftime('%Y%m%d')}_{hour}",
            event_type=EventType.TRAFFIC_CONGESTION,
            severity=severity,
            location=location,
            affected_nodes=[],  # Will be populated by graph integration
            start_time=date.replace(hour=hour, minute=random.randint(0, 59)),
            duration_hours=duration,
            impact_factors=impact_factors,
            description=f"Heavy traffic congestion in {location} - {severity.value} severity"
        )
    
    def _create_accident_event(self, location: str, date: datetime) -> TransportEvent:
        """Create an accident event"""
        hour = random.randint(6, 22)  # Accidents more likely during daytime
        
        severity = random.choices(
            [Severity.LOW, Severity.MEDIUM, Severity.HIGH, Severity.CRITICAL],
            weights=[0.5, 0.3, 0.15, 0.05]
        )[0]
        
        duration = {
            Severity.LOW: random.uniform(0.5, 2),
            Severity.MEDIUM: random.uniform(2, 4),
            Severity.HIGH: random.uniform(4, 8),
            Severity.CRITICAL: random.uniform(6, 12)
        }[severity]
        
        impact_factors = {
            'speed_reduction': {
                Severity.LOW: 0.7,
                Severity.MEDIUM: 0.5,
                Severity.HIGH: 0.3,
                Severity.CRITICAL: 0.1
            }[severity],
            'route_blockage': severity == Severity.CRITICAL,
            'detour_distance': random.uniform(5, 20) if severity != Severity.LOW else 0
        }
        
        return TransportEvent(
            event_id=f"accident_{location}_{date.strftime('%Y%m%d')}_{hour}",
            event_type=EventType.ACCIDENT,
            severity=severity,
            location=location,
            affected_nodes=[],
            start_time=date.replace(hour=hour, minute=random.randint(0, 59)),
            duration_hours=duration,
            impact_factors=impact_factors,
            description=f"Traffic accident in {location} - {severity.value} impact"
        )
    
    def _create_strike_event(self, location: str, date: datetime) -> TransportEvent:
        """Create an industrial strike event"""
        # Strikes typically start in the morning
        start_hour = random.choice([6, 7, 8])
        
        # Strikes last multiple days
        duration_hours = random.uniform(24, 72)  # 1-3 days
        
        impact_factors = {
            'transport_availability': 0.3,  # 70% reduction
            'cost_increase': 2.5,  # 150% increase
            'freight_priority': 'low'
        }
        
        return TransportEvent(
            event_id=f"strike_{location}_{date.strftime('%Y%m%d')}",
            event_type=EventType.INDUSTRIAL_STRIKE,
            severity=Severity.HIGH,
            location=location,
            affected_nodes=[],
            start_time=date.replace(hour=start_hour, minute=0),
            duration_hours=duration_hours,
            impact_factors=impact_factors,
            description=f"Industrial strike affecting transport in {location}"
        )
    
    def _generate_festival_events(self, location: str, date: datetime) -> List[TransportEvent]:
        """Generate festival-related traffic events"""
        events = []
        
        if random.random() < 0.3:  # 30% chance during festival season
            event = TransportEvent(
                event_id=f"festival_{location}_{date.strftime('%Y%m%d')}",
                event_type=EventType.FESTIVAL_TRAFFIC,
                severity=Severity.MEDIUM,
                location=location,
                affected_nodes=[],
                start_time=date.replace(hour=18, minute=0),  # Evening events
                duration_hours=random.uniform(4, 8),
                impact_factors={
                    'speed_reduction': 0.5,
                    'congestion_factor': 2.5,
                    'parking_availability': 0.2
                },
                description=f"Festival traffic congestion in {location}"
            )
            events.append(event)
        
        return events
    
    def _generate_monsoon_events(self, location: str, date: datetime) -> List[TransportEvent]:
        """Generate monsoon-related events"""
        events = []
        
        if random.random() < 0.4:  # 40% chance during monsoon
            event = TransportEvent(
                event_id=f"monsoon_{location}_{date.strftime('%Y%m%d')}",
                event_type=EventType.WEATHER_DISRUPTION,
                severity=random.choice([Severity.MEDIUM, Severity.HIGH]),
                location=location,
                affected_nodes=[],
                start_time=date.replace(hour=random.randint(14, 18)),  # Afternoon rains
                duration_hours=random.uniform(2, 6),
                impact_factors={
                    'road_impact': 0.6,
                    'rail_impact': 0.85,
                    'visibility_reduction': 0.7,
                    'flood_risk': 0.3
                },
                description=f"Monsoon rains affecting transport in {location}"
            )
            events.append(event)
        
        return events
    
    def _generate_random_events(self, date: datetime) -> List[TransportEvent]:
        """Generate random events"""
        events = []
        
        for event_type, probability in self.event_probabilities.items():
            if random.random() < probability:
                # Generate random event
                location = random.choice(list(self.location_profiles.keys()))
                
                if event_type == EventType.ROAD_MAINTENANCE:
                    event = self._create_maintenance_event(location, date, 'road')
                elif event_type == EventType.RAIL_MAINTENANCE:
                    event = self._create_maintenance_event(location, date, 'rail')
                elif event_type == EventType.RAIL_DELAY:
                    event = self._create_rail_delay_event(location, date)
                elif event_type == EventType.FUEL_PRICE_CHANGE:
                    event = self._create_fuel_price_event(date)
                else:
                    continue  # Skip other types for now
                
                events.append(event)
        
        return events
    
    def _create_maintenance_event(self, location: str, date: datetime, 
                                mode: str) -> TransportEvent:
        """Create maintenance event"""
        # Maintenance typically happens at night
        start_hour = random.choice([22, 23, 0, 1, 2])
        
        return TransportEvent(
            event_id=f"maintenance_{mode}_{location}_{date.strftime('%Y%m%d')}",
            event_type=EventType.ROAD_MAINTENANCE if mode == 'road' else EventType.RAIL_MAINTENANCE,
            severity=Severity.MEDIUM,
            location=location,
            affected_nodes=[],
            start_time=date.replace(hour=start_hour, minute=0),
            duration_hours=random.uniform(4, 8),
            impact_factors={
                'route_availability': 0.5 if mode == 'road' else 0.7,
                'detour_required': mode == 'road'
            },
            description=f"Scheduled {mode} maintenance in {location}"
        )

    def _create_rail_delay_event(self, location: str, date: datetime) -> TransportEvent:
        """Create a rail-delay event with yard/station dwell impacts."""
        start_hour = random.choice([5, 6, 7, 12, 18, 21, 22])
        severity = random.choices(
            [Severity.LOW, Severity.MEDIUM, Severity.HIGH],
            weights=[0.45, 0.4, 0.15]
        )[0]
        duration = {
            Severity.LOW: random.uniform(2, 4),
            Severity.MEDIUM: random.uniform(4, 8),
            Severity.HIGH: random.uniform(8, 16),
        }[severity]
        yard_delay = {
            Severity.LOW: random.uniform(0.5, 1.0),
            Severity.MEDIUM: random.uniform(1.0, 2.5),
            Severity.HIGH: random.uniform(2.5, 5.0),
        }[severity]
        delay_multiplier = {
            Severity.LOW: 1.15,
            Severity.MEDIUM: 1.35,
            Severity.HIGH: 1.65,
        }[severity]
        return TransportEvent(
            event_id=f"rail_delay_{location}_{date.strftime('%Y%m%d')}_{start_hour}",
            event_type=EventType.RAIL_DELAY,
            severity=severity,
            location=location,
            affected_nodes=[],
            start_time=date.replace(hour=start_hour, minute=random.randint(0, 59)),
            duration_hours=duration,
            impact_factors={
                'delay_multiplier': delay_multiplier,
                'yard_delay_hours': yard_delay,
                'cost_increase': 1.05 + 0.08 * (delay_multiplier - 1.0) * 10,
                'co2_increase': 1.02 + 0.04 * (delay_multiplier - 1.0) * 10,
            },
            description=f"Rail corridor delay in {location} with yard congestion"
        )
    
    def _create_fuel_price_event(self, date: datetime) -> TransportEvent:
        """Create fuel price change event"""
        price_change = random.uniform(-5, 10)  # -5% to +10%
        
        return TransportEvent(
            event_id=f"fuel_price_{date.strftime('%Y%m%d')}",
            event_type=EventType.FUEL_PRICE_CHANGE,
            severity=Severity.LOW if abs(price_change) < 3 else Severity.MEDIUM,
            location="all",
            affected_nodes=[],
            start_time=date.replace(hour=0, minute=0),
            duration_hours=24,  # Daily price change
            impact_factors={
                'fuel_price_change_percent': price_change,
                'cost_adjustment': 1 + (price_change / 100)
            },
            description=f"Fuel price change: {price_change:+.1f}%"
        )
    
    def _is_festival_season(self, date: datetime) -> bool:
        """Check if date is during major festival season"""
        # Diwali season (Oct-Nov), Ganesh festival (Aug-Sep)
        month = date.month
        return month in [8, 9, 10, 11]
    
    def _is_monsoon_season(self, date: datetime) -> bool:
        """Check if date is during monsoon season"""
        # Monsoon in Western India: June to September
        month = date.month
        return month in [6, 7, 8, 9]
    
    def _validate_event(self, event: TransportEvent) -> bool:
        """Validate event data"""
        if event.duration_hours <= 0:
            return False
        if event.start_time > datetime.now() + timedelta(days=30):  # Too far future
            return False
        return True
    
    def add_event(self, event: TransportEvent):
        """Add a new event to the system"""
        self.active_events.append(event)
        self.event_history.append(event)
        logger.info(f"Added event: {event.event_type.value} at {event.location}")
    
    def remove_event(self, event_id: str):
        """Remove an event by ID"""
        self.active_events = [e for e in self.active_events if e.event_id != event_id]
        logger.info(f"Removed event: {event_id}")
    
    def get_active_events(self, current_time: datetime) -> List[TransportEvent]:
        """Get all currently active events"""
        return [e for e in self.active_events if e.is_active(current_time)]
    
    def get_events_by_location(self, location: str, 
                              current_time: datetime) -> List[TransportEvent]:
        """Get active events for a specific location"""
        return [e for e in self.active_events 
                if e.location == location and e.is_active(current_time)]
    
    def calculate_event_impact(self, route_segments: List[Dict], 
                             current_time: datetime) -> Dict:
        """Calculate total impact of active events on a route"""
        total_impact = {
            'time_multiplier': 1.0,
            'cost_multiplier': 1.0,
            'co2_multiplier': 1.0,
            'affected_segments': [],
            'warnings': []
        }
        
        active_events = self.get_active_events(current_time)
        
        for i, segment in enumerate(route_segments):
            segment_location = segment.get('location', 'unknown')
            segment_mode = segment.get('mode', 'road')
            
            segment_impact = {
                'time_factor': 1.0,
                'cost_factor': 1.0,
                'co2_factor': 1.0,
                'events': []
            }
            
            # Check events affecting this segment
            for event in active_events:
                if self._event_affects_segment(event, segment):
                    segment_impact['events'].append(event.event_id)

                    # Rail-specific delay and maintenance logic.
                    if segment_mode == 'rail' and event.event_type == EventType.RAIL_DELAY:
                        delay_multiplier = float(event.impact_factors.get('delay_multiplier', 1.2))
                        yard_delay_hours = float(event.impact_factors.get('yard_delay_hours', 0.0))
                        # Approximate yard/station dwell as multiplicative time factor.
                        segment_impact['time_factor'] *= delay_multiplier * (1.0 + yard_delay_hours / 8.0)
                        segment_impact['cost_factor'] *= float(event.impact_factors.get('cost_increase', 1.1))
                        segment_impact['co2_factor'] *= float(event.impact_factors.get('co2_increase', 1.03))
                    elif segment_mode == 'rail' and event.event_type == EventType.RAIL_MAINTENANCE:
                        availability = float(event.impact_factors.get('route_availability', 0.7))
                        segment_impact['time_factor'] *= max(1.0, 1.0 / max(availability, 0.2))
                        segment_impact['cost_factor'] *= 1.12
                        segment_impact['co2_factor'] *= 1.03
                    else:
                        # Generic impacts (road-focused events and shared disruptions).
                        if 'speed_reduction' in event.impact_factors:
                            reduction = float(event.impact_factors['speed_reduction'])
                            segment_impact['time_factor'] /= max(reduction, 0.1)
                            segment_impact['co2_factor'] *= max(0.7, reduction)
                        if 'cost_increase' in event.impact_factors:
                            segment_impact['cost_factor'] *= float(event.impact_factors['cost_increase'])
                    
                    if event.severity in [Severity.HIGH, Severity.CRITICAL]:
                        total_impact['warnings'].append(
                            f"{event.event_type.value} at {segment_location}: {event.description}"
                        )
            
            # Update total impact
            total_impact['time_multiplier'] *= segment_impact['time_factor']
            total_impact['cost_multiplier'] *= segment_impact['cost_factor']
            total_impact['co2_multiplier'] *= segment_impact['co2_factor']
            
            if segment_impact['events']:
                total_impact['affected_segments'].append({
                    'segment_index': i,
                    'location': segment_location,
                    'events': segment_impact['events']
                })
        
        return total_impact
    
    def _event_affects_segment(self, event: TransportEvent, segment: Dict) -> bool:
        """Check if an event affects a specific route segment"""
        segment_location = segment.get('location', '').lower()
        event_location = event.location.lower()
        
        if event_location == 'all':
            return True
        
        if segment_location == event_location:
            return True
        
        # Check if event affects the transport mode
        if event.event_type in [EventType.ROAD_MAINTENANCE] and segment.get('mode') == 'road':
            return True
        elif event.event_type in [EventType.RAIL_MAINTENANCE, EventType.RAIL_DELAY] and segment.get('mode') == 'rail':
            return True
        
        return False
    
    def get_event_statistics(self, days: int = 30) -> Dict:
        """Get statistics about recent events"""
        cutoff_date = datetime.now() - timedelta(days=days)
        recent_events = [e for e in self.event_history if e.start_time >= cutoff_date]
        
        stats = {
            'total_events': len(recent_events),
            'by_type': {},
            'by_severity': {},
            'by_location': {},
            'average_duration': 0,
            'most_common_type': None
        }
        
        if recent_events:
            # Count by type
            for event in recent_events:
                event_type = event.event_type.value
                stats['by_type'][event_type] = stats['by_type'].get(event_type, 0) + 1
                
                severity = event.severity.value
                stats['by_severity'][severity] = stats['by_severity'].get(severity, 0) + 1
                
                location = event.location
                stats['by_location'][location] = stats['by_location'].get(location, 0) + 1
            
            # Calculate average duration
            stats['average_duration'] = sum(e.duration_hours for e in recent_events) / len(recent_events)
            
            # Most common event type
            stats['most_common_type'] = max(stats['by_type'].items(), key=lambda x: x[1])[0]
        
        return stats


def main():
    """Test the event simulator"""
    config = {
        'simulation_enabled': True,
        'realistic_events': True
    }
    
    simulator = EventSimulator(config)
    
    # Generate events for today
    today = datetime.now()
    events = simulator.generate_daily_events(today)
    
    print(f"Generated {len(events)} events for today:")
    for event in events:
        print(f"  {event.event_type.value} at {event.location} - {event.severity.value}")
    
    # Get active events
    active = simulator.get_active_events(today)
    print(f"\nActive events: {len(active)}")
    
    # Get statistics
    stats = simulator.get_event_statistics(7)
    print(f"\nEvent statistics (last 7 days):")
    print(f"  Total events: {stats['total_events']}")
    print(f"  Most common: {stats['most_common_type']}")
    print(f"  Average duration: {stats['average_duration']:.1f} hours")


if __name__ == "__main__":
    main()
