import { useMemo, useState } from 'react';
import DeckGL from '@deck.gl/react';
import { TileLayer } from '@deck.gl/geo-layers';
import { BitmapLayer, PathLayer, ScatterplotLayer } from '@deck.gl/layers';
import { useAppStore } from '../../store/useAppStore';
import { useBustProbability, useConfidenceMap, useErrorMap } from '../../api/queries';
import { createRasterImage } from './gridUtils';
import { ScrubberBar } from './ScrubberBar';
import { MapLegend } from './MapLegend';
import { useBustPolygonLayer } from './useBustPolygonLayer';
import {
  ColorStop,
  SCALE_BUST_RISK,
  SCALE_CONFIDENCE,
  SCALE_ERROR_DIVERGING,
} from '../../theme/colormaps';

function interpolateScale(scale: ColorStop[], t: number): [number, number, number] {
  const clamped = Math.max(0, Math.min(1, t));
  let lower = scale[0];
  let upper = scale[scale.length - 1];
  for (let i = 0; i < scale.length - 1; i++) {
    if (clamped >= scale[i].stop && clamped <= scale[i + 1].stop) {
      lower = scale[i];
      upper = scale[i + 1];
      break;
    }
  }
  const span = upper.stop - lower.stop;
  const frac = span === 0 ? 0 : (clamped - lower.stop) / span;
  return [
    Math.round(lower.rgba[0] + (upper.rgba[0] - lower.rgba[0]) * frac),
    Math.round(lower.rgba[1] + (upper.rgba[1] - lower.rgba[1]) * frac),
    Math.round(lower.rgba[2] + (upper.rgba[2] - lower.rgba[2]) * frac),
  ];
}

const getConfidenceColor = (val: number): [number, number, number, number] => {
  const norm = Math.max(0, Math.min(1, val > 1.0 ? val / 100.0 : val));
  const [r, g, b] = interpolateScale(SCALE_CONFIDENCE, norm);
  // Keep low-confidence pockets prominent while letting basemap topography breathe under stable regions.
  const a = norm < 0.35 ? 215 : norm < 0.65 ? 175 : 115;
  return [r, g, b, a];
};

const getBustColor = (val: number): [number, number, number, number] => {
  const norm = Math.max(0, Math.min(1, val));
  if (norm < 0.05) return [0, 0, 0, 0];
  const [r, g, b] = interpolateScale(SCALE_BUST_RISK, norm);
  const a = norm >= 0.7 ? 225 : norm >= 0.45 ? 195 : norm >= 0.2 ? 145 : 75;
  return [r, g, b, a];
};

const getErrorColor = (val: number): [number, number, number, number] => {
  const normalized = Math.max(0, Math.min(1, (val + 5) / 10));
  const [r, g, b] = interpolateScale(SCALE_ERROR_DIVERGING, normalized);
  const a = Math.abs(val) > 0.15 ? 195 : 55;
  return [r, g, b, a];
};

export const RiskMap = () => {
  const {
    runId,
    viewState,
    setViewState,
    selectedCell,
    setSelectedCell,
    activeRaster,
    opacity,
    leadTime,
    variable,
    theme,
  } = useAppStore();

  const [hoverCoord, setHoverCoord] = useState<[number, number] | null>(null);

  const { data: confidenceData } = useConfidenceMap(runId, leadTime);
  const { data: bustData } = useBustProbability(
    activeRaster === 'p_bust' && runId
      ? { run_id: runId, variables: [variable], lead_times: [leadTime] }
      : null
  );
  const { data: errorData } = useErrorMap(
    runId,
    variable,
    activeRaster === 'error' || activeRaster === 'baseline' ? activeRaster : null,
    leadTime
  );
  const bustLayer = useBustPolygonLayer();

  const rasterLayer = useMemo(() => {
    if (activeRaster === 'confidence' && confidenceData) {
      const { values, grid } = confidenceData;
      const imageData = createRasterImage(values, grid, getConfidenceColor);
      return new BitmapLayer({
        id: 'confidence-raster',
        bounds: [grid.lon_min, grid.lat_min, grid.lon_max, grid.lat_max],
        image: imageData,
        opacity,
        pickable: false,
        textureParameters: { 10241: 9729, 10240: 9729 },
      });
    }

    if (activeRaster === 'p_bust' && bustData?.layers?.length) {
      const layer = bustData.layers.find((l) => l.variable === variable && l.lead_time === leadTime) ?? bustData.layers[0];
      const grid = bustData.grid;
      if (layer && grid) {
        const imageData = createRasterImage(layer.values, grid, getBustColor);
        return new BitmapLayer({
          id: 'p-bust-raster',
          bounds: [grid.lon_min, grid.lat_min, grid.lon_max, grid.lat_max],
          image: imageData,
          opacity,
          pickable: false,
          textureParameters: { 10241: 9729, 10240: 9729 },
        });
      }
    }

    if ((activeRaster === 'error' || activeRaster === 'baseline') && errorData) {
      const { values, grid } = errorData;
      const imageData = createRasterImage(values, grid, getErrorColor);
      return new BitmapLayer({
        id: 'error-raster',
        bounds: [grid.lon_min, grid.lat_min, grid.lon_max, grid.lat_max],
        image: imageData,
        opacity,
        pickable: false,
        textureParameters: { 10241: 9729, 10240: 9729 },
      });
    }

    return null;
  }, [confidenceData, bustData, errorData, activeRaster, opacity, variable, leadTime]);

  const baseTileUrl =
    theme === 'light'
      ? 'https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Light_Gray_Base/MapServer/tile/{z}/{y}/{x}'
      : 'https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Dark_Gray_Base/MapServer/tile/{z}/{y}/{x}';

  const refTileUrl =
    theme === 'light'
      ? 'https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Light_Gray_Reference/MapServer/tile/{z}/{y}/{x}'
      : 'https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Dark_Gray_Reference/MapServer/tile/{z}/{y}/{x}';

  const layers = useMemo(() => {
    const graticuleColor: [number, number, number, number] =
      theme === 'light' ? [51, 65, 85, 40] : [203, 213, 225, 32];
    const domainColor: [number, number, number, number] =
      theme === 'light' ? [29, 111, 209, 140] : [88, 166, 255, 115];

    const gridLines: { path: [number, number][] }[] = [];
    for (let lat = 10; lat <= 35; lat += 5) {
      gridLines.push({ path: [[68.0, lat], [99.75, lat]] });
    }
    for (let lon = 70; lon <= 95; lon += 5) {
      gridLines.push({ path: [[lon, 6.0], [lon, 37.75]] });
    }

    const baseLayers: any[] = [
      new TileLayer({
        id: `basemap-tiles-${theme}`,
        data: baseTileUrl,
        minZoom: 0,
        maxZoom: 19,
        tileSize: 256,
        renderSubLayers: (props) => {
          const { boundingBox } = props.tile;
          return new BitmapLayer(props, {
            data: undefined,
            image: props.data,
            bounds: [boundingBox[0][0], boundingBox[0][1], boundingBox[1][0], boundingBox[1][1]],
          });
        },
      }),
      rasterLayer,
      bustLayer,
      new TileLayer({
        id: `label-tiles-${theme}`,
        data: refTileUrl,
        minZoom: 0,
        maxZoom: 19,
        tileSize: 256,
        renderSubLayers: (props) => {
          const { boundingBox } = props.tile;
          return new BitmapLayer(props, {
            data: undefined,
            image: props.data,
            bounds: [boundingBox[0][0], boundingBox[0][1], boundingBox[1][0], boundingBox[1][1]],
          });
        },
      }),
      new PathLayer({
        id: 'graticule',
        data: gridLines,
        pickable: false,
        widthMinPixels: 1,
        getColor: graticuleColor,
        getPath: (d: any) => d.path,
      }),
      new PathLayer({
        id: 'domain-boundary',
        data: [
          {
            path: [
              [68.0, 6.0],
              [99.75, 6.0],
              [99.75, 37.75],
              [68.0, 37.75],
              [68.0, 6.0],
            ],
          },
        ],
        pickable: false,
        widthMinPixels: 1.5,
        getColor: domainColor,
        getPath: (d: any) => d.path,
      }),
    ];

    if (selectedCell) {
      baseLayers.push(
        new ScatterplotLayer({
          id: 'selected-cell-reticle',
          data: [{ position: [selectedCell[1], selectedCell[0]] }],
          pickable: false,
          stroked: true,
          filled: true,
          radiusUnits: 'pixels',
          getPosition: (d: any) => d.position,
          getRadius: 7,
          getFillColor: [43, 132, 232, 70],
          getLineColor: [255, 255, 255, 235],
          lineWidthMinPixels: 2,
        })
      );
    }

    return baseLayers.filter(Boolean);
  }, [rasterLayer, bustLayer, theme, baseTileUrl, refTileUrl, selectedCell]);

  return (
    <div className="w-full h-full relative bg-inset overflow-hidden cursor-crosshair">
      <DeckGL
        viewState={viewState}
        onViewStateChange={({ viewState: vs }) => setViewState(vs as any)}
        controller={true}
        layers={layers}
        onHover={(info) => {
          if (info.coordinate && info.coordinate.length >= 2) {
            setHoverCoord([info.coordinate[1], info.coordinate[0]]);
          } else {
            setHoverCoord(null);
          }
        }}
        onClick={(info) => {
          if (info.coordinate && info.coordinate.length >= 2) {
            const [lon, lat] = info.coordinate;
            if (lat >= 6.0 && lat <= 37.75 && lon >= 68.0 && lon <= 99.75) {
              setSelectedCell([lat, lon]);
            }
          }
        }}
        getCursor={({ isHovering }) => (isHovering ? 'pointer' : 'crosshair')}
      />

      {/* Station / Cursor Coordinate Readout */}
      <div className="absolute top-3 left-3 z-10 pointer-events-none flex items-center gap-2 bg-bg-panel/90 border border-border px-2.5 py-1 rounded text-[11px] font-mono text-text-muted">
        <span className="text-text-primary font-medium">INDIA 0.25°</span>
        {hoverCoord && (
          <>
            <span className="text-border">|</span>
            <span>
              {hoverCoord[0].toFixed(2)}°N, {hoverCoord[1].toFixed(2)}°E
            </span>
          </>
        )}
      </div>

      <MapLegend />
      <ScrubberBar />
    </div>
  );
};
