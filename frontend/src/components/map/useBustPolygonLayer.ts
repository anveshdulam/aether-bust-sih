import { useMemo } from 'react';
import { GeoJsonLayer } from '@deck.gl/layers';
import { useBustDetections } from '../../api/queries';
import { useAppStore } from '../../store/useAppStore';
import { SCALE_BUST_RISK } from '../../theme/colormaps';

const getPolygonColor = (val: number): [number, number, number, number] => {
  const normalized = Math.max(0, Math.min(1, val));

  let lower = SCALE_BUST_RISK[0];
  let upper = SCALE_BUST_RISK[SCALE_BUST_RISK.length - 1];

  for (let i = 0; i < SCALE_BUST_RISK.length - 1; i++) {
    if (normalized >= SCALE_BUST_RISK[i].stop && normalized <= SCALE_BUST_RISK[i + 1].stop) {
      lower = SCALE_BUST_RISK[i];
      upper = SCALE_BUST_RISK[i + 1];
      break;
    }
  }

  const range = upper.stop - lower.stop;
  const frac = range === 0 ? 0 : (normalized - lower.stop) / range;

  const r = Math.round(lower.rgba[0] + (upper.rgba[0] - lower.rgba[0]) * frac);
  const g = Math.round(lower.rgba[1] + (upper.rgba[1] - lower.rgba[1]) * frac);
  const b = Math.round(lower.rgba[2] + (upper.rgba[2] - lower.rgba[2]) * frac);
  return [r, g, b, 95];
};

export const useBustPolygonLayer = () => {
  const { runId, activeRaster, opacity, setSelectedCell, leadTime, variable } = useAppStore();
  const { data: detections } = useBustDetections(runId, leadTime);

  return useMemo(() => {
    if (!detections || activeRaster !== 'p_bust') return null;

    const varDetections = detections.filter(
      (d: any) => (!d.variable || d.variable === variable) && (d.geometry || d.polygon)
    );
    if (!varDetections.length) return null;

    const geojsonData = {
      type: 'FeatureCollection',
      features: varDetections.map((d: any) => ({
        type: 'Feature',
        geometry: d.geometry ?? d.polygon,
        properties: {
          detection_id: d.detection_id,
          peak_probability: d.peak_probability,
          mean_probability: d.mean_probability,
          dominant_driver: d.dominant_driver,
          bbox: d.bbox,
          centroid: d.centroid?.coordinates ?? null,
        },
      })),
    };

    return new GeoJsonLayer({
      id: 'bust-polygon-layer',
      data: geojsonData as any,
      opacity: Math.min(1, opacity),
      stroked: true,
      filled: true,
      extruded: false,
      getFillColor: (f: any) => getPolygonColor(f.properties.peak_probability),
      getLineColor: [248, 250, 252, 200],
      getLineWidth: 1.5,
      lineWidthMinPixels: 1.5,
      pickable: true,
      onClick: (info: any) => {
        if (info.object) {
          const props = info.object.properties;
          if (Array.isArray(props.centroid) && props.centroid.length === 2) {
            setSelectedCell([props.centroid[1], props.centroid[0]]);
          } else if (Array.isArray(props.bbox) && props.bbox.length === 4) {
            const [lonMin, latMin, lonMax, latMax] = props.bbox;
            setSelectedCell([(latMin + latMax) / 2, (lonMin + lonMax) / 2]);
          }
        }
      },
    });
  }, [detections, activeRaster, opacity, setSelectedCell, variable]);
};
