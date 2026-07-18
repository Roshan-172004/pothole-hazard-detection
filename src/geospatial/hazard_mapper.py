"""Geospatial analysis and hazard mapping"""
import folium
from folium import plugins
import numpy as np
from typing import List, Dict, Tuple
from pathlib import Path
from src.utils.logger import logger

class HazardMapper:
    """Create hazard maps and geospatial analysis"""
    
    def __init__(self, center_coords: Tuple[float, float] = (37.7749, -122.4194)):
        """
        Initialize hazard mapper
        
        Args:
            center_coords: Map center coordinates (lat, lon)
        """
        self.center_coords = center_coords
        self.hazards = []
    
    def add_hazard(self, lat: float, lon: float, hazard_type: str, 
                   severity: float, timestamp: str = None):
        """
        Add detected hazard to map
        
        Args:
            lat: Latitude
            lon: Longitude
            hazard_type: Type of hazard (pothole, crack, debris)
            severity: Severity score (0-1)
            timestamp: Detection timestamp
        """
        self.hazards.append({
            'lat': lat,
            'lon': lon,
            'type': hazard_type,
            'severity': severity,
            'timestamp': timestamp
        })
    
    def create_heatmap(self, output_path: str = 'hazard_heatmap.html'):
        """
        Create hazard density heatmap
        
        Args:
            output_path: Output HTML file path
        """
        # Create base map
        m = folium.Map(
            location=self.center_coords,
            zoom_start=13,
            tiles='OpenStreetMap'
        )
        
        # Prepare data for heatmap
        if self.hazards:
            heat_data = [[h['lat'], h['lon'], h['severity']] for h in self.hazards]
            
            # Add heatmap layer
            plugins.HeatMap(heat_data, radius=15, blur=25, max_zoom=1).add_to(m)
            
            # Add markers
            for hazard in self.hazards:
                color = self._get_color_by_severity(hazard['severity'])
                folium.CircleMarker(
                    location=[hazard['lat'], hazard['lon']],
                    radius=5,
                    popup=f"{hazard['type'].upper()}<br>Severity: {hazard['severity']:.2f}",
                    color=color,
                    fill=True,
                    fillOpacity=0.7
                ).add_to(m)
        
        # Save map
        m.save(output_path)
        logger.info(f"Heatmap saved: {output_path}")
    
    def create_risk_map(self, output_path: str = 'risk_map.html'):
        """
        Create risk assessment map
        
        Args:
            output_path: Output HTML file path
        """
        m = folium.Map(
            location=self.center_coords,
            zoom_start=13,
            tiles='OpenStreetMap'
        )
        
        # Add hazard markers
        for hazard in self.hazards:
            color = self._get_color_by_severity(hazard['severity'])
            icon_char = self._get_icon_by_type(hazard['type'])
            
            folium.Marker(
                location=[hazard['lat'], hazard['lon']],
                popup=f"""
                <b>{hazard['type'].upper()}</b><br>
                Severity: {hazard['severity']:.2f}<br>
                Time: {hazard['timestamp']}
                """,
                icon=folium.Icon(color=color, icon=icon_char)
            ).add_to(m)
        
        m.save(output_path)
        logger.info(f"Risk map saved: {output_path}")
    
    @staticmethod
    def _get_color_by_severity(severity: float) -> str:
        """
        Get color based on severity
        
        Args:
            severity: Severity score (0-1)
        
        Returns:
            Color name
        """
        if severity < 0.3:
            return 'green'
        elif severity < 0.6:
            return 'yellow'
        elif severity < 0.8:
            return 'orange'
        else:
            return 'red'
    
    @staticmethod
    def _get_icon_by_type(hazard_type: str) -> str:
        """
        Get icon based on hazard type
        
        Args:
            hazard_type: Type of hazard
        
        Returns:
            Icon character
        """
        icons = {
            'pothole': 'exclamation',
            'crack': 'warning',
            'debris': 'trash',
            'road_marking_damage': 'sign',
            'patch': 'ban'
        }
        return icons.get(hazard_type, 'info')
    
    def get_hazard_statistics(self) -> Dict:
        """
        Get hazard statistics
        
        Returns:
            Dictionary with statistics
        """
        if not self.hazards:
            return {'total': 0, 'by_type': {}, 'severity_avg': 0}
        
        by_type = {}
        total_severity = 0
        
        for hazard in self.hazards:
            h_type = hazard['type']
            by_type[h_type] = by_type.get(h_type, 0) + 1
            total_severity += hazard['severity']
        
        return {
            'total': len(self.hazards),
            'by_type': by_type,
            'severity_avg': total_severity / len(self.hazards) if self.hazards else 0
        }
