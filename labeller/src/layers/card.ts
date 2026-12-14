// The markup of the layer-controls card. Copied from app/label_app.html: the legend box (116-124), the
// `#ctrl-right` head (125-130), the Wayback card (167-213) and the Earth Engine card (245-301) VERBATIM,
// except that the Earth Engine card has lost the pixel inspector (251-264: it needs the app's `s2Chip`).
// The Basemap card is the app's (214-243) with the batch overlays (yellow cell, 5 km square, 100 m square,
// other samples, "show the 5 km square") taken out and, NEW, the embedding overlay's checkbox, the V / B
// buttons and the "On screen" read-out put in. The app's Batch and Shortcuts cards are not here.
export const CARD_HTML = `
    <!-- The layer legend: its own floating box, left of the controls stack and
         bottom-aligned to it (js: syncLegendBox). Not inside #ctrl-right, which
         scrolls and collapses. -->
    <aside id="ee-legend-box" style="display:none" aria-label="Layer legend">
      <div class="lg-head"><span id="ee-legend-title">Legend</span>
        <button type="button" id="ee-legend-close" aria-label="Hide legend"
                title="Hide this legend (the layer stays on)">×</button></div>
      <div id="ee-legend"></div>
    </aside>
    <div id="ctrl-right">
      <div class="controls-head">
        <span class="title">Map controls</span>
        <button id="btn-cards" title="Collapse or expand all map-control sections.">⌃ Hide</button>
      </div>

      <div class="card" id="c-wayback">
        <button type="button" class="hdr" data-toggle="b-wayback" aria-expanded="true"
             aria-controls="b-wayback">🕑 Esri Wayback imagery <span class="caret" aria-hidden="true">▾</span></button>
        <div id="b-wayback">
          <!-- This is the master switch for the app's own instrument, and it
               was an unremarkable checkbox above six dead controls. Said as
               what it is, and the disabled state below now says why. -->
          <label class="master"><input type="checkbox" id="wb-on"><span>
            <b>Turn on archive imagery</b> — compare the two target years</span></label>
          <div class="row">
            <button id="wb-prev" title="Older capture" disabled>‹</button>
            <select id="wb-select" aria-label="Capture date (left)" disabled><option>loading…</option></select>
            <button id="wb-next" title="Newer capture" disabled>›</button>
          </div>
          <!-- CHECKED by default. Most of the 196 releases re-serve older
               tiles, so an unfiltered list offers the interpreter ~180 dates
               that are the same picture -- and the endpoint snap can land on
               one of them. -->
          <label title="Filter the list to releases containing new imagery at this sample; most releases reuse older imagery.">
            <input type="checkbox" id="wb-local" checked disabled> only releases with new imagery at this sample</label>
          <label title="The map left of the divider uses the first date; the map right of it uses the second date.">
            <input type="checkbox" id="wb-compare" disabled> ⇆ compare two dates with a swipe divider</label>
          <div class="row" id="wb-row-b" style="display:none">
            <button id="wb-b-prev" title="Older capture (right side)">‹</button>
            <select id="wb-b-select" aria-label="Capture date (right)"></select>
            <button id="wb-b-next" title="Newer capture (right side)">›</button>
          </div>
          <div class="row">
            <button id="wb-snap" style="flex:1" disabled
              title="Left = the release closest to 2018, right = the newest. The task is a 2018→2024 comparison, so this is the default worth starting from.">
              Set nearest imagery to 2018 ⇆ 2024</button>
          </div>
          <div class="row">
            <span style="color:var(--muted)" id="wb-op-lab">Opacity</span>
            <input type="range" id="wb-opacity" min="0" max="100" value="100" disabled
                   aria-labelledby="wb-op-lab" style="flex:1">
          </div>
          <div class="note" id="wb-note"
            title="The archive lists release dates, but a release may reuse older imagery. The local capture date for the 10 m label square is shown below when available.">
            Release dates can differ from the local image capture date
            <span style="cursor:help">ⓘ</span></div>
          <div class="note" id="wb-meta" style="display:none"></div>
          <div class="note" id="wb-click" style="display:none"
            title="Capture dates saved with the label always refer to the 10 m label square, not another location you clicked."></div>
        </div>
      </div>


      <div class="card" id="c-layers">
        <button type="button" class="hdr" data-toggle="b-layers" aria-expanded="true"
             aria-controls="b-layers">🗺 Basemap &amp; overlays <span class="caret" aria-hidden="true">▾</span></button>
        <div id="b-layers">
          <div class="row">
            <select id="base-select" aria-label="Basemap">
              <option value="esri" selected>Esri World Imagery</option>
              <option value="carto">Dark map (the example's own style)</option>
              <option value="esri-labels">Esri imagery + place labels</option>
              <optgroup label="Sentinel-2 cloudless (10 m)" id="base-eox"></optgroup>
              <option value="osm">OpenStreetMap</option>
            </select>
          </div>
          <label><input type="checkbox" id="ov-embed" checked>
            <span>AlphaEarth embedding overlay — <b>Space</b> hides every layer but the basemap</span></label>
          <div id="nor-box" style="display:none" data-testid="norway-map">
            <label><input type="checkbox" id="nor-on">
              <span>Country classification map <span id="nor-name" class="note" style="display:inline"></span></span></label>
            <div class="row">
              <select id="nor-layer" aria-label="Country map product" style="flex:1"></select>
              <input type="range" id="nor-op" min="0.1" max="1" step="0.05" value="0.7" aria-label="Country map opacity"
                title="Opacity" style="width:80px">
            </div>
            <div id="nor-mosaics" data-testid="nor-mosaics" style="display:flex;flex-direction:column;gap:2px;margin:2px 0 4px"></div>
            <div id="nor-vis" style="display:none" data-testid="nor-vis">
              <div class="row"><span class="note" style="width:92px">Layer</span>
                <select id="nor-kind" style="flex:1" aria-label="Country map layer">
                  <option value="class">Class map</option>
                  <option value="prob">Max-class probability</option>
                  <option value="blend">Class × confidence</option>
                </select></div>
              <div class="row" id="nor-blend-row" style="display:none"><span class="note" style="width:92px">Confidence as</span>
                <select id="nor-blend" style="flex:1" aria-label="Confidence style">
                  <option value="suppress">Suppress (fade to grey)</option>
                  <option value="shade">Shade (darken, hillshade-like)</option>
                </select></div>
              <div class="row"><span class="note" style="width:92px">Show</span>
                <select id="nor-filter" style="flex:1" aria-label="Class filter">
                  <option value="all">All classes</option>
                  <option value="change">Change only (from ≠ to)</option>
                  <option value="stable">Stable only (from = to)</option>
                </select></div>
              <label><input type="checkbox" id="nor-lowconf"> <span>Low confidence only (max p &lt; t)</span></label>
              <div class="row" id="nor-t-row" style="display:none">
                <input type="range" id="nor-t" min="0.12" max="1" step="0.01" value="0.5" style="flex:1" aria-label="Confidence threshold">
                <output id="nor-t-val" class="note">0.50</output></div>
              <div class="note" id="nor-noprobs" style="display:none">No probability files beside this map: the probability layers and the confidence filter are off.</div>
            </div>
            <div class="note" id="nor-vis-note" style="display:none" data-testid="nor-vis-note">Layer (class, probability, class × confidence), change/stable and confidence filters: Model maps ▸ Display.</div>
            <div class="note" id="nor-val" aria-live="polite"
              title="The Norway map's class at the selected cell (the full-resolution 10 m pixel)."></div>
            <div id="nor-legend" style="display:none;font-size:11.5px;line-height:1.35;margin-top:4px"></div>
          </div>
          <div class="row">
            <button id="btn-year-a" style="flex:1" title="Show the 2018 member of the active imagery source (key V)">2018 <kbd>V</kbd></button>
            <button id="btn-year-b" style="flex:1" title="Show the 2024 member of the active imagery source (key B)">2024 <kbd>B</kbd></button>
          </div>
          <div class="note" id="img-year" aria-live="polite"
            title="What the map is showing now. V and B switch the active imagery source to its 2018 or 2024 member: a single Wayback release (swipe off), Sentinel-2 cloudless, or the Dynamic World / ESRI land-cover pair."></div>
        </div>
      </div>

      <div class="card aux" id="c-ee">
        <button type="button" class="hdr" data-toggle="b-ee" aria-expanded="true"
             aria-controls="b-ee">🌍 Earth Engine <span class="caret" aria-hidden="true">▾</span></button>
        <div id="b-ee">
          <div class="row"><button id="ee-signin" style="flex:1">Connect Earth Engine</button></div>
          <div id="ee-layers" style="display:none">
            <div id="ee-presets"></div>
            <div class="row">
              <span style="color:var(--muted)" id="ee-op-lab">Opacity</span>
              <input type="range" id="ee-opacity" min="0" max="100" value="70"
                     aria-labelledby="ee-op-lab" style="flex:1">
            </div>
            <div id="ee-layer-note" style="display:none"></div>
          </div>
          <div class="note" id="ee-note">Optional reference layers. You can
            classify and save every sample without them. Interpret the imagery
            first, then use these products as supporting evidence.</div>
          <details id="ee-setup-wrap">
            <summary>⚙ Connection setup (administrators)</summary>
            <div class="note" style="margin-top:4px">Project administrators
              configure these values for the deployment. Ecologists normally do
              not need to change them.</div>
            <div class="row">
              <span style="color:var(--muted);white-space:nowrap">project</span>
              <input type="text" id="ee-project" spellcheck="false"
                placeholder="your-earthengine-project"
                title="The Cloud project registered for Earth Engine. This browser remembers it.">
            </div>
            <div id="ee-setup">
              <div class="row">
                <span style="color:var(--muted);white-space:nowrap">client id</span>
                <input type="text" id="ee-client" spellcheck="false"
                  placeholder="…apps.googleusercontent.com"
                  title="Made once per deployment, then shared by everyone who opens this page. It cannot be borrowed: a Web client validates the JavaScript origin exactly.">
              </div>
              <div class="row">
                <button id="ee-console" style="flex:1">make one in the Cloud Console ↗</button>
                <button id="ee-copy-origin" title="Copy this page's origin, which is what the client id has to authorise.">copy origin</button>
              </div>
            </div>
          </details>
        </div>
      </div>

    </div>`;
