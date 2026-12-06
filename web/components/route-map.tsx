"use client";

import { useEffect, useRef, useState } from "react";
import { cabinApi } from "@/lib/api";
import type { DrivingRoute } from "@/lib/types";

function AmapPreview({ url }: {url: string}) {
  const [failed, setFailed] = useState(false);
  return failed ? <p className="service-footnote">路线预览暂不可用，可通过上方链接打开高德地图。</p> : (
    <div className="service-map amap-preview">
      <img src={url} alt="高德地图驾车路线预览，A 为起点，B 为终点" loading="lazy"
        width={800} height={375} onError={() => setFailed(true)} />
    </div>
  );
}

function OsmRouteMap({ route }: {route: DrivingRoute}) {
  const container = useRef<HTMLDivElement>(null);
  const [tileError, setTileError] = useState(false);

  useEffect(() => {
    let disposed = false;
    let destroy: (() => void) | undefined;
    void import("leaflet").then((leaflet) => {
      if (disposed || !container.current) return;
      const map = leaflet.map(container.current, { scrollWheelZoom: false });
      destroy = () => map.remove();
      leaflet.tileLayer("https://tile.openstreetmap.org/{z}/{x}/{y}.png", {
        maxZoom: 19,
        attribution: '© <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a>',
      }).on("tileerror", () => setTileError(true)).on("tileload", () => setTileError(false)).addTo(map);
      const points = route.coordinates.map(([lon, lat]): [number, number] => [lat, lon]);
      const bounds = leaflet.polyline(points, { color: "#235943", weight: 5, opacity: .9 }).addTo(map).getBounds();
      const stops = [
        { place: route.origin, label: "起点" },
        ...(route.waypoints ?? []).map((place, index) => ({ place, label: `途经点 ${index + 1}` })),
        { place: route.destination, label: "终点" },
      ];
      for (const { place, label } of stops) {
        leaflet.circleMarker([place.lat, place.lon], {
          color: "#194834", fillColor: "#fff", fillOpacity: 1, radius: 6, weight: 2,
        }).bindTooltip(label).addTo(map);
        bounds.extend([place.lat, place.lon]);
      }
      map.fitBounds(bounds, { padding: [28, 28], maxZoom: 15 });
    }).catch(() => { if (!disposed) setTileError(true); });
    return () => {
      disposed = true;
      destroy?.();
    };
  }, [route]);

  return <>
    <div className="service-map" ref={container} aria-label="驾车路线地图" />
    {tileError && <p className="service-footnote">地图暂未完整加载，可以查看路线详情或打开地图链接。</p>}
  </>;
}

export default function RouteMap({ route }: {route: DrivingRoute}) {
  if (route.coordinate_system === "gcj02") {
    if (route.coordinates.length < 2) return null;
    const url = cabinApi.amapPreviewUrl(route.coordinates);
    return <AmapPreview url={url} key={url} />;
  }
  return <OsmRouteMap route={route} />;
}
