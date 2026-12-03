# caltable.py
# a calibration table class
#
#    Copyright (C) 2018 Andrew Chael
#
#    This program is free software: you can redistribute it and/or modify
#    it under the terms of the GNU General Public License as published by
#    the Free Software Foundation, either version 3 of the License, or
#    (at your option) any later version.
#
#    This program is distributed in the hope that it will be useful,
#    but WITHOUT ANY WARRANTY; without even the implied warranty of
#    MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
#    GNU General Public License for more details.
#
#    You should have received a copy of the GNU General Public License
#    along with this program.  If not, see <http://www.gnu.org/licenses/>.


import copy
import os
import warnings

import matplotlib.pyplot as plt
import numpy as np
import scipy.interpolate

import ehtim.const_def as ehc
import ehtim.io.load
import ehtim.io.save
import ehtim.observing.obs_helpers as obsh
from ehtim.observing import pol_conventions
from ehtim.warnings import MixedPolConventionWarning

##################################################################################################
# Caltable object
##################################################################################################

# Any optional time-dependent D-term tables are saved beside the gain files,
# opened with a version line. Gain files keep their headerless 5-column format.
DTERM_FILE_SUFFIX = '_dterms.txt'
DTERM_FILE_HEADER = '# ehtim caltable dterms format v1: time_mjd d1re d1im d2re d2im'


class Caltable:
    """A calibration table of time-dependent station gains and leakage (D-terms).

       Gains and D-terms live in separate per-site tables, each with its own
       time column; a single-row table represents a time-constant quantity.
       Each site's D-term table is reduced to one value (median by default) in
       its tarr row.
       A site with no D-term table uses the D-terms in the tarr, assumed fixed
       over the observation.

       Attributes:
           source (str): The source name
           ra (float): The source Right Ascension in fractional hours
           dec (float): The source declination in fractional degrees
           mjd (int): The integer MJD of the observation
           rf (float): The observation frequency in Hz
           bw (float): The observation bandwidth in Hz
           timetype (str): How to interpret tstart and tstop; either 'GMST' or 'UTC'

           tarr (numpy.recarray): The array of telescope data with datatype DTARR
           tkey (dict): A dictionary of rows in the tarr for each site name

           gains (dict): keys are sites in tarr, entries are gain tables of type DTCAL
           dterms (dict): keys are sites in tarr, entries are D-term tables of type
                          DTDTERM. Empty when the table carries no leakage solution.
           data (dict): backwards-compatible alias for ``gains``; it is the live
                        dict, so in-place mutation through it is visible on the table

    """

    def __init__(self, ra, dec, rf, bw, datadict, tarr, dtermdict=None,
                 source=ehc.SOURCE_DEFAULT, mjd=ehc.MJD_DEFAULT, timetype='UTC',
                 dterm_reduce_method='median'):
        """A Calibration Table.

           Args:
               ra (float): The source Right Ascension in fractional hours
               dec (float): The source declination in fractional degrees
               rf (float): The observation frequency in Hz
               mjd (int): The integer MJD of the observation
               bw (float): The observation bandwidth in Hz

               datadict (dict):  keys are sites in tarr, entries are gain tables of
                                 type DTCAL. Legacy tables are upgraded automatically.
               tarr (numpy.recarray): The array of telescope data with datatype DTARR
               dtermdict (dict): keys are sites in tarr, entries are D-term tables of
                                 type DTDTERM, on their own time grid. When given, it
                                 replaces anything split out of ``datadict``.

               source (str): The source name
               mjd (int): The integer MJD of the observation
               timetype (str): How to interpret tstart and tstop; either 'GMST' or 'UTC'
               dterm_reduce_method (str): 'median' or 'mean', how a D-term table is
                                          reduced to the single value in the tarr

           Returns:
               (Caltable): an Caltable object
        """

        # Set the various parameters
        self.source = str(source)
        self.ra = float(ra)
        self.dec = float(dec)
        self.rf = float(rf)
        self.bw = float(bw)
        self.mjd = int(mjd)

        if timetype not in ['GMST', 'UTC']:
            raise Exception("timetype must by 'GMST' or 'UTC'")
        self.timetype = timetype

        if dterm_reduce_method not in ('median', 'mean'):
            raise ValueError("dterm_reduce_method must be 'median' or 'mean'")
        self.dterm_reduce_method = dterm_reduce_method

        # Dictionary of array indices for site names
        self.tarr = ehc.upgrade_tarr(tarr)
        self.tkey = {self.tarr[i]['site']: i for i in range(len(self.tarr))}

        # Store the gains, upgrading any legacy per-site tables
        if not isinstance(datadict, dict):
            raise TypeError("datadict must be a dict of per-site gain tables "
                            f"keyed by site name, got {type(datadict).__name__}")
        self.gains = {site: self._datatable_to_site_basis(site, ehc.upgrade_caltable(d))
                      for site, d in datadict.items()}

        self.dterms = {}
        if dtermdict is not None:
            if not isinstance(dtermdict, dict):
                raise TypeError("dtermdict must be a dict keyed by site name, "
                                f"got {type(dtermdict).__name__}")
            self.dterms = {}
            for site, table in dtermdict.items():
                site_dterms = ehc._normalize_recarray(table)
                if site_dterms is not None and len(site_dterms):
                    self.dterms[site] = self._datatable_to_site_basis(site, site_dterms,
                                                                      dterms=True)
        self.reduce_dterms_to_tarr()

    def reduce_dterms_to_tarr(self):
        """Write each site's D-term table into its tarr row as one value.

        Uses self.dterm_reduce_method; the median is taken separately on the
        real and imaginary parts. Sites without a D-term table keep their tarr values.
        """
        sites = [site for site in self.dterms if site in self.tkey]
        if not sites:
            return
        self.tarr = self.tarr.copy()  # never write into the caller's tarr
        for site in sites:
            i = self.tkey[site]
            for field in ('d_p1', 'd_p2'):
                d = self.dterms[site][field]
                if self.dterm_reduce_method == 'median':
                    self.tarr[field][i] = np.median(d.real) + 1j * np.median(d.imag)
                else:
                    self.tarr[field][i] = np.mean(d)

    def _datatable_to_site_basis(self, site, table, dterms=False):
        """Return a site's gain or D-term table in the dtype for its feed_type.

        A circular table on a linear site gets relabelled with a zero-copy view,
        the way Obsdata upgrades legacy data. Any other mismatch raises.
        """
        if table is None or site not in self.tkey:
            return table
        feed_type = self.tarr[self.tkey[site]]['feed_type']
        if feed_type not in ehc.CAL_DTYPES_BY_FEED:
            raise NotImplementedError(f"site {site} has feed_type {feed_type!r}; "
                                      "caltables support only 'rl' and 'xy' feeds")
        gain_t, dterm_t = ehc.CAL_DTYPES_BY_FEED[feed_type]
        target, legacy = (dterm_t, ehc.DTDTERM) if dterms else (gain_t, ehc.DTCAL)
        target = np.dtype(target)
        if table.dtype == target:
            return table
        if table.dtype == np.dtype(legacy):
            return table.view(target)
        raise Exception(f"site {site} has feed_type {feed_type!r} but its table "
                        f"has fields {table.dtype.names}")

    @property
    def data(self):
        """The gain table, under its legacy name.

        Returns the live ``gains`` dict, so callers that mutate through
        ``ct.data[site]`` or reassign ``ct.data[site] = ...`` still act on the
        table itself.
        """
        return self.gains

    @data.setter
    def data(self, datadict):
        # normalize like the constructor does
        if not isinstance(datadict, dict):
            raise TypeError("data must be a dict of per-site gain tables "
                            f"keyed by site name, got {type(datadict).__name__}")
        normalized = {site: self._datatable_to_site_basis(site, ehc.upgrade_caltable(t))
                      for site, t in datadict.items()}
        # keep the caller's own dict when nothing needed reshaping
        if all(normalized[site] is datadict[site] for site in normalized):
            normalized = datadict
        self.gains = normalized

    def __setstate__(self, state):
        # upgrade old pickled caltables to the current schema, on a copy of
        # the state dict since a directly passed one belongs to the caller
        state = dict(state)

        if 'tarr' in state:
            state['tarr'] = ehc.upgrade_tarr(state['tarr'])

        # deal with pickles from before the old 'data' attribute was renamed
        # to 'gains' ('data' is a property now and would shadow the entry)
        if 'data' in state:
            legacy = state.pop('data')
            if 'gains' not in state:  # never overwrite new-style state
                if isinstance(legacy, dict):
                    state['gains'] = {site: ehc.upgrade_caltable(d)
                                      for site, d in legacy.items()}
                else:
                    # old __init__ stored non-dict datadicts verbatim
                    state['gains'] = legacy
        state.setdefault('dterms', {})
        state.setdefault('dterm_reduce_method', 'median')
        self.__dict__.update(state)

    def copy(self):
        """Copy the observation object.

           Args:

           Returns:
               (Caltable): a deep copy of the Caltable object.
        """
        return copy.deepcopy(self)

    def plot_dterms(self, sites='all', label=None, legend=True, clist=ehc.SCOLORS,
                    rangex=False, rangey=False, markersize=2 * ehc.MARKERSIZE,
                    show=True, grid=True, export_pdf=""):
        """Make a plot of the D-terms.

           Plots one point per site from the tarr. For a site with a D-term
           table, that point is the table reduced by self.dterm_reduce_method.

           Args:
               sites (list) : list of sites to plot
               label (str) : title for plot
               legend (bool) : add telescope legend or not
               clist (list) : list of colors for different stations
               rangex (list) : lower and upper x-axis limits
               rangey (list) : lower and upper y-axis limits
               markersize (float) : marker size
               show (bool) : display the plot or not
               grid (bool) : add a grid to the plot or not
               export_pdf (str) : save a pdf file to this path

           Returns:
               matplotlib.axes
        """
        # sites: a site can carry leakage without gains, so take both dicts
        all_sites = list(self.gains.keys())
        all_sites += [site for site in self.dterms if site not in self.gains]

        if (isinstance(sites,str) and sites.lower() == 'all'):
            sites = all_sites

        if isinstance(sites,str):
            sites = [sites]

        if len(sites)==0:
            sites = all_sites

        keys = [self.tkey[site] for site in sites]

        axes = plot_tarr_dterms(self.tarr, keys=keys, label=label, legend=legend, clist=clist,
                                rangex=rangex, rangey=rangey, markersize=markersize,
                                show=show, grid=grid, export_pdf=export_pdf)

        return axes

    def plot_gains(self, sites, gain_type='amp', pol='p1', label=None,
                   ang_unit='deg', timetype=False, yscale='log', legend=True,
                   clist=ehc.SCOLORS, rangex=False, rangey=False, markersize=[ehc.MARKERSIZE],
                   show=True, grid=False, axislabels=True, axis=False, export_pdf=""):
        """Plot gains on multiple sites vs time.
           Args:
               sites (list): a list of site names for which to plot gains. Empty list is all sites.
               gain_type (str): 'amp' or 'phase'
               pol (str): 'R', 'L', 'X', 'Y', 'p1', 'p2' or 'both'.
                          'p1'/'p2' work on any site; 'R'/'L'/'X'/'Y' must match its feed_type
               ang_unit (str): phase unit 'deg' or 'rad'
               timetype (str): 'GMST' or 'UTC'
               yscale (str): 'log' or 'lin',
               clist (list): list of colors for the plot
               label (str): base label for legend

               rangex (list): [xmin, xmax] x-axis (time) limits
               rangey (list): [ymin, ymax] y-axis (gain) limits

               legend (bool): Plot legend if True
               grid (bool): Plot gridlines if True
               axislabels (bool): Show axis labels if True
               show (bool): Display the plot if true
               axis (matplotlib.axes.Axes): add plot to this axis
               markersize (int): size of plot markers
               export_pdf (str): path to pdf file to save figure

           Returns:
               (matplotlib.axes.Axes): Axes object with the plot
        """

        colors = iter(clist)

        if timetype is False:
            timetype = self.timetype
        if timetype not in ['GMST', 'UTC', 'utc', 'gmst']:
            raise Exception("timetype should be 'GMST' or 'UTC'!")
        if gain_type not in ['amp', 'phase']:
            raise Exception("gain_type must be 'amp' or 'phase'  ")

        if pol not in ['R', 'L', 'X', 'Y', 'p1', 'p2', 'both']:
            raise Exception("pol must be 'R', 'L', 'X', 'Y', 'p1', 'p2' or 'both'")
        pols = ['p1', 'p2'] if pol == 'both' else [pol]

        if ang_unit == 'deg':
            angle = ehc.DEGREE
        else:
            angle = 1.0

        # axis
        if axis:
            x = axis
        else:
            fig = plt.figure()
            x = fig.add_subplot(1, 1, 1)

        # sites
        if (isinstance(sites,str) and sites.lower() == 'all'):
            sites = sorted(list(self.gains.keys()))

        if isinstance(sites,str):
            sites = [sites]

        if len(sites)==0:
            sites = sorted(list(self.gains.keys()))

        if len(markersize) == 1:
            markersize = markersize * np.ones(len(sites))

        # plot gain on each site
        tmins, tmaxes, gmins, gmaxes = [], [], [], []
        for s in range(len(sites)):
            site = sites[s]
            times = self.gains[site]['time']
            if timetype in ['UTC', 'utc'] and self.timetype == 'GMST':
                times = obsh.gmst_to_utc(times, self.mjd)
            elif timetype in ['GMST', 'gmst'] and self.timetype == 'UTC':
                times = obsh.utc_to_gmst(times, self.mjd)

            color = next(colors)
            for ip, p in enumerate(pols):
                # numpy raises if the site has no such field, e.g. 'X' on an 'rl' site
                gains = self.gains[site][p.lower() + 'scale']

                if gain_type == 'amp':
                    gains = np.abs(gains)
                    ylabel = r'$|G|$'

                if gain_type == 'phase':
                    gains = np.angle(gains) / angle
                    if ang_unit == 'deg':
                        ylabel = r'arg($|G|$) ($^\circ$)'
                    else:
                        ylabel = r'arg($|G|$) (radian)'

                tmins.append(np.min(times))
                tmaxes.append(np.max(times))
                gmins.append(np.min(gains))
                gmaxes.append(np.max(gains))

                # Plot the data
                if label is None:
                    bllabel = str(site)
                else:
                    bllabel = label + ' ' + str(site)
                if len(pols) > 1:
                    # gain fields are named rscale/lscale or xscale/yscale; take the letter
                    bllabel += ' ' + self.gains[site].dtype.names[ip + 1][0].upper()
                plt.plot(times, gains, color=color, marker=['o', 's'][ip],
                         markersize=markersize[s], label=bllabel, linestyle='none')

        if not rangex:
            rangex = [np.min(tmins) - 0.2 * np.abs(np.min(tmins)),
                      np.max(tmaxes) + 0.2 * np.abs(np.max(tmaxes))]
            if np.any(np.isnan(np.array(rangex))):
                print("Warning: NaN in data x range: specifying rangex to default")
                rangex = [0, 24]
        if not rangey:
            rangey = [np.min(gmins) - 0.2 * np.abs(np.min(gmins)),
                      np.max(gmaxes) + 0.2 * np.abs(np.max(gmaxes))]
            if np.any(np.isnan(np.array(rangey))):
                print("Warning: NaN in data x range: specifying rangey to default")
                rangey = [1.e-2, 1.e2]

        plt.plot(np.linspace(rangex[0], rangex[1], 5), np.ones(5), 'k--')
        x.set_xlim(rangex)
        x.set_ylim(rangey)

        # labels
        if axislabels:
            x.set_xlabel(self.timetype + ' (hr)')
            x.set_ylabel(ylabel)
            plt.title(f'Caltable gains for {self.source} on day {self.mjd}')

        if legend:
            plt.legend()

        if yscale == 'log':
            x.set_yscale('log')
        if grid:
            x.grid()
        if export_pdf != "" and not axis:
            fig.savefig(export_pdf, bbox_inches='tight')
        if show:
            #plt.show(block=False)
            ehc.show_noblock()

        return x

    def enforce_positive(self, method='median', min_gain=0.9, sites=[], verbose=True):
        """Enforce that caltable gains are not low
           (e.g., that sites are not significantly more sensitive than estimated).
           By rescaling the entire gain curve to enforce a specified minimum site gain.

           Args:
               caltab (Caltable): Input Caltable with station gains
               method (str): 'median', 'mean', or 'min'
               min_gain (float): Site gains above this value are not modified.
               sites (list): List of sites to check and adjust. For sites=[], all sites are fixed.
               verbose (bool): If True, print corrections.

           Returns:
               (Caltable): Axes object with the plot
        """

        if len(sites) == 0:
            sites = self.gains.keys()

        caltab_pos = self.copy()
        for site in self.gains.keys():
            if site not in sites:
                continue
            if len(self.gains[site]['p1scale']) == 0:
                continue

            if method == 'min':
                sitemin = np.min([np.abs(self.gains[site]['p1scale']),
                                  np.abs(self.gains[site]['p2scale'])])
            elif method == 'mean':
                sitemin = np.mean([np.abs(self.gains[site]['p1scale']),
                                   np.abs(self.gains[site]['p2scale'])])
            elif method == 'median':
                sitemin = np.median([np.abs(self.gains[site]['p1scale']),
                                     np.abs(self.gains[site]['p2scale'])])
            else:
                print('Method ' + method + ' not recognized!')
                return caltab_pos

            if sitemin < min_gain:
                if verbose:
                    print(method + ' gain for ' + site + ' is ' + str(sitemin) + '. Rescaling.')
                caltab_pos.gains[site]['p1scale'] /= sitemin
                caltab_pos.gains[site]['p2scale'] /= sitemin
            else:
                if verbose:
                    print(method + ' gain for ' + site + ' is ' + str(sitemin) + '. Not adjusting.')

        return caltab_pos

    # TODO default extrapolation?
    def pad_scans(self, maxdiff=60, padtype='median'):
        """Pad data points around scans.

           Args:
               maxdiff (float): "scan" separation length (seconds)
               padtype (str): padding type, 'endval' or 'median'

           Returns:
               (Caltable):  a padded caltable object
        """

        outdict = {}
        scopes = list(self.gains.keys())
        for scope in scopes:
            if np.any(self.gains[scope] is None) or len(self.gains[scope]) == 0:
                continue

            caldata = copy.deepcopy(self.gains[scope])

            # Gather data into "scans"
            # TODO we could use a scan table for this as well!
            gathered_data = []
            scandata = [caldata[0]]
            for i in range(1, len(caldata)):
                if (caldata[i]['time'] - caldata[i - 1]['time']) * 3600 > maxdiff:
                    scandata = np.array(scandata, dtype=caldata.dtype)
                    gathered_data.append(scandata)
                    scandata = [caldata[i]]
                else:
                    scandata.append(caldata[i])

            # This adds the last scan
            scandata = np.array(scandata, dtype=caldata.dtype)
            gathered_data.append(scandata)

            # Compute padding values and pad scans
            for i in range(len(gathered_data)):
                gg = gathered_data[i]

                # Generic feed names throughout, so a linear-feed table pads
                # as itself instead of being recast as circular.
                timepre = gg['time'][0] - maxdiff / 2. / 3600.
                timepost = gg['time'][-1] + maxdiff / 2. / 3600.

                if padtype == 'median':  # pad with median scan value
                    pre1 = post1 = np.median(gg['p1scale'])
                    pre2 = post2 = np.median(gg['p2scale'])
                elif padtype == 'endval':  # pad with endpoints
                    pre1 = gg['p1scale'][0]
                    post1 = gg['p1scale'][-1]
                    pre2 = gg['p2scale'][0]
                    post2 = gg['p2scale'][-1]
                else:  # pad with ones
                    pre1 = post1 = 1.
                    pre2 = post2 = 1.

                valspre = np.array([(timepre, pre1, pre2)], dtype=caldata.dtype)
                valspost = np.array([(timepost, post1, post2)], dtype=caldata.dtype)

                gg = np.insert(gg, 0, valspre)
                gg = np.append(gg, valspost)

                # output data table
                if i == 0:
                    caldata_out = gg
                else:
                    caldata_out = np.append(caldata_out, gg)

            try:
                caldata_out  # TODO: refractor to avoid using exception
            except NameError:
                print("No gathered_data")
            else:
                outdict[scope] = caldata_out

        # padding is a gain-table operation; leakage rides along untouched
        return Caltable(self.ra, self.dec, self.rf, self.bw, outdict, self.tarr,
                        source=self.source, mjd=self.mjd, timetype=self.timetype,
                        dtermdict=copy.deepcopy(self.dterms),
                        dterm_reduce_method=self.dterm_reduce_method)

    def applycal(self, obs, interp='linear', extrapolate=None,
                 force_singlepol=False, apply_dterms=False):
        """Apply the calibration table to an observation.

           The gains are applied in the array's own feed basis: circular for an
           all-'rl' array, linear for an all-'xy' array, and per station for a
           mixed array. Data in another polrep is converted there and back.
           Feed types are read from every station in obs.tarr, with or without data.

           The round trip through another polrep mixes the sigmas: every sigma comes
           back as the rms of the four, even with unit gains. Circ data from an
           all-'xy' array with RL/LR sigmas twice RR/LL returns RR/LL about 1.6x
           larger and RL/LR about 0.8x.

           For linear feeds on frcal=True data, field rotation was removed before the
           gains, so X and Y gains that differ can only approximate the corruption.
           applycal warns when this happens.

           With apply_dterms=True the gains and then the leakage are removed, inverting
           J = G(I+D) for each station. Each site's D-term table is interpolated on its own
           time axis and holds its end values outside it (extrapolate only applies to the
           gains); a one-row table holds for the whole track, and a site without a table
           uses its value in the caltable's tarr. On frcal=True data the D-terms are rotated
           by twice the field rotation angle first, as in apply_jones_inverse; this is only
           supported for circular feeds. The sigmas are propagated through |J^-1| assuming
           the four slots have independent errors. The output has dcal=True.

           Missing values are treated as zero. Each corrected value also needs the other
           value in its row and column of the coherency matrix, which leak into it at the
           D-term level; when that neighbour is large and missing, the value is set to NaN.
           On a same-feed baseline the large ones are the parallel hands: without cross-hands
           RR and LL are still corrected, while RL and LR need both RR and LL. On a
           circular-linear baseline all four are large, so RX needs RY and LX. applycal
           warns with the number of rows with missing values and of values lost.

           Args:
               obs (Obsdata): The observation  with data to be calibrated
               interp (str): Interpolation method ('linear','nearest','cubic')
               extrapolate (bool): If True, points outside interpolation range will be extrapolated.
               force_singlepol (str): 'R', 'X' or 'p1' uses each station's first-feed gain
                                      for both feeds; 'L', 'Y' or 'p2' uses the second.
                                      'R'/'L' need an all-'rl' array, 'X'/'Y' an all-'xy' one.
               apply_dterms (bool): If True, also remove the leakage. Raises if obs.dcal is True.

           Returns:
               (Obsdata): the calibrated Obsdata object
        """
        # skip the D-term columns: the caltable copies its D-term tables into its own tarr
        fields = [n for n in self.tarr.dtype.names if n not in ('d_p1', 'd_p2')]
        if not all(np.array_equal(self.tarr[n], obs.tarr[n]) for n in fields):
            raise Exception("The telescope array in the Caltable is not the same as in the Obsdata")

        if apply_dterms and obs.dcal:
            raise ValueError("applycal: obs.dcal is True, so the leakage is marked as already "
                             "removed; set obs.dcal = False if it is still in the data.")

        if self.dterms and not apply_dterms:
            warnings.warn(
                "This cal table carries time-dependent D-terms for "
                f"{', '.join(sorted(self.dterms))}, but apply_dterms is False: "
                "the leakage is left in the data.",
                MixedPolConventionWarning, stacklevel=2)

        if extrapolate is True:  # extrapolate can be a tuple or numpy array
            fill_value = "extrapolate"
        else:
            fill_value = extrapolate

        # gains are per feed, so correct the data in the array's feed basis
        feeds = set(obs.tarr['feed_type'])
        if feeds == {'rl'}:
            cal_polrep = 'circ'
        elif feeds == {'xy'}:
            cal_polrep = 'lin'
        elif len(feeds) > 1:
            cal_polrep = 'mixed'
        else:
            raise NotImplementedError(f"applycal supports only 'rl' and 'xy' feeds, got {feeds}")

        # same limit as make_jones: the rotated leakage is only derived for circular feeds
        if apply_dterms and obs.frcal and feeds != {'rl'}:
            raise NotImplementedError(
                "applycal: apply_dterms=True on frcal=True data is only supported for "
                "circular feeds; for linear or mixed feeds use frcal=False data.")

        singlepol = {False: None, None: None, 'R': 'p1', 'L': 'p2', 'X': 'p1', 'Y': 'p2',
                     'p1': 'p1', 'p2': 'p2'}
        if force_singlepol not in singlepol:
            raise ValueError("force_singlepol must be 'R', 'L', 'X', 'Y', 'p1' or 'p2'")
        if ((force_singlepol in ('R', 'L') and feeds != {'rl'})
                or (force_singlepol in ('X', 'Y') and feeds != {'xy'})):
            raise ValueError(f"force_singlepol={force_singlepol!r} does not match the "
                             f"array's feed_types {sorted(feeds)}; use 'p1' or 'p2'")
        singlepol = singlepol[force_singlepol]

        orig_polrep = obs.polrep
        if obs.polrep != cal_polrep:
            if cal_polrep == 'mixed':
                linear = sorted(obs.tarr['site'][obs.tarr['feed_type'] != 'rl'])
                raise ValueError(f"cannot calibrate polrep={obs.polrep!r} data from a mixed-feed "
                                 "array; there is no single feed basis to convert it to "
                                 f"(linear-feed stations in obs.tarr: {', '.join(linear)})")
            obs = obs.switch_polrep(cal_polrep)

        p1interp = {}
        p2interp = {}
        skipsites = []
        for s in range(0, len(self.tarr)):
            site = self.tarr[s]['site']

            try:
                self.gains[site]
            except KeyError:
                skipsites.append(site)
                print(f"No Calibration  Data for {site} !")
                continue

            time_mjd = self.gains[site]['time'] / 24.0 + self.mjd
            p1interp[site] = relaxed_interp1d(time_mjd, self.gains[site]['p1scale'], kind=interp,
                                              fill_value=fill_value, bounds_error=False)
            p2interp[site] = relaxed_interp1d(time_mjd, self.gains[site]['p2scale'], kind=interp,
                                              fill_value=fill_value, bounds_error=False)

        dinterp = {}
        if apply_dterms:
            for row in self.tarr:
                site = row['site']
                if site in self.dterms:
                    table = self.dterms[site]
                    time_mjd = table['time'] / 24.0 + self.mjd
                    dvals = (table['d_p1'], table['d_p2'])
                else:  # no D-term table: the tarr value holds for the whole track
                    time_mjd = [0.0]
                    dvals = ([row['d_p1']], [row['d_p2']])
                dinterp[site] = [_track_interp1d(time_mjd, d, interp) for d in dvals]

            # the obs tarr D-terms are not used; say so when they differ from the applied ones
            ignored = []
            for row in obs.tarr:
                own = self.tarr[self.tkey[row['site']]]
                if ((row['d_p1'] or row['d_p2'])
                        and (row['d_p1'] != own['d_p1'] or row['d_p2'] != own['d_p2'])):
                    ignored.append(row['site'])
            if ignored:
                warnings.warn(
                    f"applycal: obs.tarr D-terms for {', '.join(sorted(ignored))} differ from the cal "
                    "table's and are ignored; the cal table's D-terms are applied.",
                    MixedPolConventionWarning, stacklevel=2)

        # field rotation does not commute with unequal X/Y gains, so a diagonal
        # gain table only approximates the corruption on frcal=True linear data
        if obs.frcal and singlepol is None:
            unequal = sorted(
                site for site in obs.tarr['site'][obs.tarr['feed_type'] == 'xy']
                if site in p1interp
                and np.any(self.gains[site]['p1scale'] != self.gains[site]['p2scale']))
            if unequal:
                warnings.warn(
                    f"Linear-feed stations {', '.join(unequal)} have different X and Y "
                    "gains, but obs.frcal is True: field rotation was removed before the "
                    "gains, so a diagonal gain table only approximates the corruption.",
                    MixedPolConventionWarning, stacklevel=2)

        # p1/p2 are each station's own feeds in every polrep, so one formula covers all
        bllist = obs.bllist()
        datatable = []
        n_partial = n_lost = 0
        for bl_obs in bllist:
            t1 = bl_obs['t1'][0]
            t2 = bl_obs['t2'][0]
            time_mjd = bl_obs['time'] / 24.0 + obs.mjd

            if t1 in skipsites:
                p1scale1 = p2scale1 = np.array(1.)
            else:
                p1scale1 = p1interp[t1](time_mjd)
                p2scale1 = p2interp[t1](time_mjd)
            if t2 in skipsites:
                p1scale2 = p2scale2 = np.array(1.)
            else:
                p1scale2 = p1interp[t2](time_mjd)
                p2scale2 = p2interp[t2](time_mjd)

            if singlepol == 'p1':
                p2scale1 = p1scale1
                p2scale2 = p1scale2

            if singlepol == 'p2':
                p1scale1 = p2scale1
                p1scale2 = p2scale2

            if apply_dterms:
                corrected = _remove_jones(obs, bl_obs, time_mjd, dinterp,
                                          (p1scale1, p2scale1), (p1scale2, p2scale2))
                slots = ('p1p1', 'p1p2', 'p2p1', 'p2p2')
                missing = np.array([np.isnan(bl_obs[s + 'vis']) | np.isnan(bl_obs[s + 'sigma'])
                                    for s in slots])
                n_partial += np.count_nonzero(missing.any(0) & ~missing.all(0))
                n_lost += np.count_nonzero(~missing & np.isnan([corrected[s + 'vis']
                                                                for s in slots]))
                datatable.append(corrected)
                continue

            p1p1scale = p1scale1 * p1scale2.conj()
            p2p2scale = p2scale1 * p2scale2.conj()
            p1p2scale = p1scale1 * p2scale2.conj()
            p2p1scale = p2scale1 * p1scale2.conj()

            bl_obs['p1p1vis'] = (bl_obs['p1p1vis']) * p1p1scale
            bl_obs['p2p2vis'] = (bl_obs['p2p2vis']) * p2p2scale
            bl_obs['p1p2vis'] = (bl_obs['p1p2vis']) * p1p2scale
            bl_obs['p2p1vis'] = (bl_obs['p2p1vis']) * p2p1scale

            bl_obs['p1p1sigma'] = bl_obs['p1p1sigma'] * np.abs(p1p1scale)
            bl_obs['p2p2sigma'] = bl_obs['p2p2sigma'] * np.abs(p2p2scale)
            bl_obs['p1p2sigma'] = bl_obs['p1p2sigma'] * np.abs(p1p2scale)
            bl_obs['p2p1sigma'] = bl_obs['p2p1sigma'] * np.abs(p2p1scale)

            datatable.append(bl_obs)

        if n_partial:
            warnings.warn(
                f"applycal: {n_partial} of {len(obs.data)} rows have some correlations missing. "
                "Their leakage was removed treating the missing values as zero; "
                f"{n_lost} values with a large missing value leaking into them are now NaN.",
                MixedPolConventionWarning, stacklevel=2)

        if len(datatable):
            datatable = np.hstack(datatable)

        calobs = ehtim.obsdata.Obsdata(obs.ra, obs.dec, obs.rf, obs.bw,
                                       np.array(datatable), obs.tarr,
                                       polrep=obs.polrep, scantable=obs.scans, source=obs.source,
                                       mjd=obs.mjd, ampcal=obs.ampcal, phasecal=obs.phasecal,
                                       opacitycal=obs.opacitycal,
                                       dcal=obs.dcal or apply_dterms,
                                       frcal=obs.frcal, timetype=obs.timetype)
        if orig_polrep != cal_polrep:
            calobs = calobs.switch_polrep(orig_polrep)

        return calobs

    def merge(self, caltablelist, interp='linear', extrapolate=1):
        """Merge the calibration table with a list of other calibration tables

           Args:
               caltablelist (list): The list of caltables to be merged
               interp (str): Interpolation method ('linear','nearest','cubic')
               extrapolate (bool): If True, points outside interpolation range will be extrapolated.

           Returns:
               (Caltable): the merged Caltable object
        """

        if extrapolate is True:  # extrapolate can be a tuple or numpy array
            fill_value = "extrapolate"
        else:
            fill_value = extrapolate

        if not hasattr(caltablelist, '__iter__'):
            caltablelist = [caltablelist]

        tarr1 = self.tarr.copy()
        tkey1 = self.tkey.copy()
        # copy the arrays, not just the dict, so the merged table never
        # writes back into this one
        data1 = {site: (table if table is None else table.copy())
                 for site, table in self.gains.items()}
        dterms1 = copy.deepcopy(self.dterms)
        for caltable in caltablelist:

            # TODO check metadata!

            # TODO CHECK ARE THEY ALL REFERENCED TO SAME MJD???
            tarr2 = caltable.tarr.copy()
            tkey2 = caltable.tkey.copy()

            # a site in both caltables must have the same feed_type
            for site in tkey1.keys() & tkey2.keys():
                if tarr1[tkey1[site]]['feed_type'] != tarr2[tkey2[site]]['feed_type']:
                    raise Exception(f"merge: site {site} has a different feed_type "
                                    "in each caltable")

            # merging time-dependent D-term tables.
            # If both caltables carry D-terms for a site, raise for now:
            # composing D-terms requires full Jones treatment.
            for site, dterm_table in caltable.dterms.items():
                if site in dterms1:
                    raise NotImplementedError(
                        f"merge: both caltables carry D-terms for site {site}. "
                        "Composing two leakage solutions is deferred; it is a "
                        "Jones product, not a gain-style multiply.")
                # if D-terms are only in the merged-in caltable, we can add them.
                # Be sure to add the tarr row; it may be missed in the gain
                # merge below.
                if site not in tkey1 and site in tkey2:
                    tarr1 = np.append(tarr1, tarr2[tkey2[site]])
                    tkey1 = {tarr1[i]['site']: i for i in range(len(tarr1))}
                dterms1[site] = copy.deepcopy(dterm_table)
            data2 = caltable.gains.copy()
            sites2 = list(data2.keys())
            sites1 = list(data1.keys())
            for site in sites2:
                if site in sites1:  # if site in both tables

                    # merge the data by interpolating
                    time1 = data1[site]['time']
                    time2 = data2[site]['time']

                    rinterp1 = relaxed_interp1d(time1, data1[site]['p1scale'],
                                                kind=interp, fill_value=fill_value,
                                                bounds_error=False)
                    linterp1 = relaxed_interp1d(time1, data1[site]['p2scale'],
                                                kind=interp, fill_value=fill_value,
                                                bounds_error=False)
                    rinterp2 = relaxed_interp1d(time2, data2[site]['p1scale'],
                                                kind=interp, fill_value=fill_value,
                                                bounds_error=False)
                    linterp2 = relaxed_interp1d(time2, data2[site]['p2scale'],
                                                kind=interp, fill_value=fill_value,
                                                bounds_error=False)

                    times_merge = np.unique(np.hstack((time1, time2)))

                    p1scale_merge = rinterp1(times_merge) * rinterp2(times_merge)
                    p2scale_merge = linterp1(times_merge) * linterp2(times_merge)

                    # put the merged data back in data1
                    # TODO can we do this faster?
                    datatable = []
                    for i in range(len(times_merge)):
                        datatable.append(
                            np.array((times_merge[i], p1scale_merge[i], p2scale_merge[i]),
                                     dtype=ehc.DTCAL))
                    data1[site] = np.array(datatable)

                # sites not in both caltables
                else:
                    if site not in tkey1.keys():
                        tarr1 = np.append(tarr1, tarr2[tkey2[site]])
                    # copy (None-safe) so the merged table does not share
                    # the input's array
                    other = data2[site]
                    data1[site] = other if other is None else other.copy()

            # update tkeys every time
            tkey1 = {tarr1[i]['site']: i for i in range(len(tarr1))}

        new_caltable = Caltable(self.ra, self.dec, self.rf, self.bw, data1, tarr1,
                                source=self.source, mjd=self.mjd, timetype=self.timetype,
                                dtermdict=dterms1,
                                dterm_reduce_method=self.dterm_reduce_method)

        return new_caltable

    def save_txt(self, obs, datadir='.', sqrt_gains=False, overwrite=False):
        """Saves a Caltable object to text files in the given directory

           Gains and D-terms go to separate per-site files; see save_caltable
           for the layout.

           Args:
               obs (Obsdata): The observation object associated with the Caltable
               datadir (str): directory to save caltable in
               sqrt_gains (bool): If True, we square gains before saving.
               overwrite (bool): If True, allow existing caltable files in datadir
                                 to be overwritten or deleted

           Returns:
        """

        return save_caltable(self, obs, datadir=datadir, sqrt_gains=sqrt_gains,
                             overwrite=overwrite)

    def scan_avg(self, obs, incoherent=True):
        """average the gains across scans.

           Args:
               obs (ehtim.Obsdata) : input observation
               incoherent (bool) : True to average gain amps, False to average amps+phase

           Returns:
               (Caltable): the averaged Caltable object
        """
        sites = list(self.gains.keys())
        ntele = len(sites)

        datatables = {}

        # iterate over each site
        for s in range(0, ntele):
            site = sites[s]

            # make a list of times that is the same value for all points in the same scan
            times = self.gains[site]['time']
            times_stable = times.copy()
            obs.add_scans()
            scans = obs.scans
            for j in range(len(times_stable)):
                for scan in scans:
                    if scan[0] <= times_stable[j] and scan[1] >= times_stable[j]:
                        times_stable[j] = scan[0]
                        break

            datatable = []
            for scan in scans:
                gains_p2 = self.gains[site]['p2scale']
                gains_p1 = self.gains[site]['p1scale']

                # if incoherent average then average the magnitude of gains
                if incoherent:
                    gains_p2 = np.abs(gains_p2)
                    gains_p1 = np.abs(gains_p1)

                # average the gains
                gains_p2_avg = np.mean(gains_p2[np.array(times_stable == scan[0])])
                gains_p1_avg = np.mean(gains_p1[np.array(times_stable == scan[0])])

                # add them to a new datatable
                datatable.append(np.array((scan[0], gains_p1_avg, gains_p2_avg), dtype=ehc.DTCAL))

            datatables[site] = np.array(datatable)

        if len(datatables) > 0:
            # the D-term table is carried over as-is
            # TODO: we may want to eventually have a function to average D-terms
            caltable = Caltable(obs.ra, obs.dec, obs.rf,
                                obs.bw, datatables, obs.tarr, source=obs.source,
                                mjd=obs.mjd, timetype=obs.timetype,
                                dtermdict=copy.deepcopy(self.dterms),
                                dterm_reduce_method=self.dterm_reduce_method)
        else:
            caltable = False

        return caltable

    def invert_gains(self):
        """Invert the gain table in place, leaving any D-term table untouched.

           Returns:
               (Caltable): self, with every gain replaced by its reciprocal
        """

        sites = self.gains.keys()

        for site in sites:
            self.gains[site]['p1scale'] = 1 / self.gains[site]['p1scale']
            self.gains[site]['p2scale'] = 1 / self.gains[site]['p2scale']

        return self


def load_caltable(obs, datadir, sqrt_gains=False):
    """Load apriori Caltable object from text files in the given directory

       Reads the per-site gain files, and the per-site D-term files beside them
       when present -- a directory written before D-terms had an on-disk slot
       simply loads with no leakage. Gain files are what makes a directory a
       cal table: with none, this returns False even if D-term files are there.

       Args:
           obs (Obsdata): The observation object associated with the Caltable
           datadir (str): directory to save caltable in
           sqrt_gains (bool): If True, we take the sqrt of table gains before loading.

       Returns:
           (Caltable): a caltable object
    """

    tarr = obs.tarr
    array_filename = datadir + '/array.txt'
    if os.path.exists(array_filename):
        tarr = ehtim.io.load.load_array_txt(array_filename).tarr

    datatables = {}
    for s in range(0, len(tarr)):

        site = tarr[s]['site']
        filename = os.path.join(datadir, obs.source + '_' + site + '.txt')
        try:
            # ndmin=2 so a one-row file still iterates as rows, not characters
            data = np.loadtxt(filename, dtype=bytes, ndmin=2).astype(str)
        except OSError:
            try:
                filename = os.path.join(datadir, site + '.txt')
                data = np.loadtxt(filename, dtype=bytes, ndmin=2).astype(str)
            except OSError:
                continue

        datatable = []

        for row in data:

            time = (float(row[0]) - obs.mjd) * 24.0  # time is given in mjd

            if len(row) == 3:
                p1scale = float(row[1])
                p2scale = float(row[2])
            elif len(row) == 5:
                p1scale = float(row[1]) + 1j * float(row[2])
                p2scale = float(row[3]) + 1j * float(row[4])
            else:
                raise Exception("cannot load caltable -- format unknown!")
            if sqrt_gains:
                p1scale = p1scale**.5
                p2scale = p2scale**.5
            datatable.append(np.array((time, p1scale, p2scale), dtype=ehc.DTCAL))

        datatables[site] = np.array(datatable)

    # D-terms, if this directory has them. Written by save_caltable next to the
    # gain files; older directories simply have none.
    dterm_tables = {}
    for s in range(0, len(tarr)):
        site = tarr[s]['site']
        filename = os.path.join(datadir, obs.source + '_' + site + DTERM_FILE_SUFFIX)
        try:
            # skip the version line explicitly: letting loadtxt treat it as a
            # comment makes numpy warn about the skipped line on every load
            with open(filename) as dterm_file:
                skiprows = 1 if dterm_file.readline().lstrip().startswith('#') else 0
            data = np.loadtxt(filename, dtype=bytes, ndmin=2,
                              skiprows=skiprows, comments=None).astype(str)
        except OSError:
            continue

        dterm_table = []
        for row in data:
            if len(row) != 5:
                raise Exception("cannot load caltable D-terms -- format unknown!")
            time = (float(row[0]) - obs.mjd) * 24.0  # time is given in mjd
            d_p1 = float(row[1]) + 1j * float(row[2])
            d_p2 = float(row[3]) + 1j * float(row[4])
            dterm_table.append(np.array((time, d_p1, d_p2), dtype=ehc.DTDTERM))

        dterm_tables[site] = np.array(dterm_table)

    if len(datatables) > 0:
        caltable = Caltable(obs.ra, obs.dec, obs.rf, obs.bw, datatables, tarr,
                            source=obs.source, mjd=obs.mjd, timetype=obs.timetype,
                            dtermdict=dterm_tables)
    else:
        print(f"COULD NOT FIND CALTABLE IN DIRECTORY {datadir}")
        caltable = False
    return caltable


def _caltable_filenames(caltable, datadir):
    """Every file save_caltable writes to or removes in datadir."""
    src = caltable.source
    names = [datadir + '/array.txt']
    for site_info in caltable.tarr:
        site = site_info['site']
        names.append(datadir + '/' + src + '_' + site + '.txt')
        names.append(datadir + '/' + src + '_' + site + DTERM_FILE_SUFFIX)
    return names


def save_caltable(caltable, obs, datadir='.', sqrt_gains=False, overwrite=False):
    """Saves a Caltable object to text files in the given directory

       Writes array.txt, one '<source>_<site>.txt' per site of gains, and one
       '<source>_<site>_dterms.txt' per site that carries time-dependent
       leakage.

       Args:
           obs (Obsdata): The observation object associated with the Caltable
           datadir (str): directory to save caltable in
           sqrt_gains (bool): If True, we square gains before saving.
           overwrite (bool): If True, allow existing caltable files in datadir
                             to be overwritten or deleted

       Returns:
    """

    if not os.path.exists(datadir):
        os.makedirs(datadir)

    # don't clobber an existing caltable unless asked
    existing = [f for f in _caltable_filenames(caltable, datadir) if os.path.exists(f)]
    if existing and not overwrite:
        raise Exception(f"{len(existing)} caltable file(s) in {datadir} would be "
                        "overwritten or deleted; pass overwrite=True to allow it")

    # The table's tarr, not the observation's: load_caltable rebuilds tarr from
    # this file, so a site only the table knows about has to appear here.
    ehtim.io.save.save_array_txt(caltable.tarr, datadir + '/array.txt')

    datatables = caltable.gains
    src = caltable.source
    for site_info in caltable.tarr:
        site = site_info['site']
        filename = datadir + '/' + src + '_' + site + '.txt'

        if len(datatables.get(site, [])) == 0:
            # a stale file would be read back as this table's gains
            if os.path.exists(filename):
                os.remove(filename)
            continue

        outfile = open(filename, 'w')
        site_data = datatables[site]
        for entry in site_data:
            time = entry['time'] / 24.0 + obs.mjd

            if sqrt_gains:
                p1scale = np.square(entry['p1scale'])
                p2scale = np.square(entry['p2scale'])
            else:
                p1scale = entry['p1scale']
                p2scale = entry['p2scale']

            p1real = float(np.real(p1scale))
            p1imag = float(np.imag(p1scale))
            p2real = float(np.real(p2scale))
            p2imag = float(np.imag(p2scale))
            outline = (str(float(time)) + ' ' +
                       str(float(p1real)) + ' ' + str(float(p1imag)) + ' ' +
                       str(float(p2real)) + ' ' + str(float(p2imag)) + '\n')
            outfile.write(outline)
        outfile.close()

    # Time-dependent D-terms go in their own per-site files. Loop over tarr, not
    # the gain sites: a site can carry leakage with no gains.
    for site_info in caltable.tarr:
        site = site_info['site']
        filename = datadir + '/' + src + '_' + site + DTERM_FILE_SUFFIX

        if len(caltable.dterms.get(site, [])) == 0:
            # a stale file would be read back as this table's leakage
            if os.path.exists(filename):
                os.remove(filename)
            continue

        with open(filename, 'w') as outfile:
            outfile.write(DTERM_FILE_HEADER + '\n')
            for entry in caltable.dterms[site]:
                time = entry['time'] / 24.0 + obs.mjd
                outline = (str(float(time)) + ' ' +
                           str(float(np.real(entry['d_p1']))) + ' ' +
                           str(float(np.imag(entry['d_p1']))) + ' ' +
                           str(float(np.real(entry['d_p2']))) + ' ' +
                           str(float(np.imag(entry['d_p2']))) + '\n')
                outfile.write(outline)

    return


def make_caltable(obs, gains, sites, times):
    """Create a Caltable object for an observation
       Args:
           obs (Obsdata): The observation object associated with the Caltable
           gains (list): list of gains (?? format ??)
           sites (list): list of sites
           times (list): list of times

       Returns:
           (Caltable): a caltable object
    """
    ntele = len(sites)
    ntimes = len(times)

    datatables = {}
    for s in range(0, ntele):
        datatable = []
        for t in range(0, ntimes):
            gain = gains[s * ntimes + t]
            datatable.append(np.array((times[t], gain, gain), dtype=ehc.DTCAL))
        datatables[sites[s]] = np.array(datatable)
    if len(datatables) > 0:
        caltable = Caltable(obs.ra, obs.dec, obs.rf,
                            obs.bw, datatables, obs.tarr, source=obs.source,
                            mjd=obs.mjd, timetype=obs.timetype)
    else:
        caltable = False

    return caltable


def relaxed_interp1d(x, y, **kwargs):
    # a single row becomes a flat segment of half-width 0.5 in the units of x;
    # D-terms use _track_interp1d instead, which holds the end values for all time
    try:
        len(x)
    except TypeError:
        x = np.asarray([x])
        y = np.asarray([y])  # allows to run on a single float number
    if len(x) == 1:
        x = np.array([-0.5, 0.5]) + x[0]
        y = np.array([1.0, 1.0]) * y[0]
    return scipy.interpolate.interp1d(x, y, **kwargs)


def _track_interp1d(x, y, kind):
    """Interpolate D-terms over the track, holding the end values outside the table.

    A single row is constant over the whole track.
    """
    if len(x) == 1:
        value = complex(y[0])
        return lambda t: np.full(np.shape(t), value, dtype=complex)
    order = np.argsort(x)
    x, y = np.asarray(x)[order], np.asarray(y)[order]
    return scipy.interpolate.interp1d(x, y, kind=kind, bounds_error=False,
                                      fill_value=(y[0], y[-1]))


def _remove_jones(obs, bl_obs, time_mjd, dinterp, scales1, scales2):
    """Remove the gains and leakage J = G(I+D) from one baseline's data table."""
    if obs.frcal:
        ang = obs.unpack_dat(bl_obs, ['el1', 'el2', 'par_ang1', 'par_ang2'], ang_unit='rad')

    jinv, feeds = [], []
    for k, scales in ((1, scales1), (2, scales2)):
        site = bl_obs[f't{k}'][0]
        row = obs.tarr[obs.tkey[site]]
        feeds.append(row['feed_type'])
        fr_d = 0.0
        if obs.frcal:  # field rotation is already out, so the leakage is rotated by twice its angle
            fr_d = 2.0 * (row['fr_elev'] * ang[f'el{k}'] + row['fr_par'] * ang[f'par_ang{k}']
                          + row['fr_off'] * ehc.DEGREE)
        d_p1, d_p2 = (f(time_mjd) for f in dinterp[site])
        # the caltable stores inverse gains, so G = diag(1/p1scale, 1/p2scale)
        J = pol_conventions.assemble_jones(1.0 / scales[0], 1.0 / scales[1], d_p1, d_p2,
                                           row['feed_type'], 0.0, fr_d)
        jinv.append(np.linalg.inv(np.broadcast_to(J, (len(bl_obs), 2, 2))))
    j1inv, j2inv_h = jinv[0], np.conj(np.swapaxes(jinv[1], -1, -2))

    slots = [['p1p1', 'p1p2'], ['p2p1', 'p2p2']]
    vis = np.stack([np.stack([bl_obs[s + 'vis'] for s in r], -1) for r in slots], -2)
    var = np.stack([np.stack([bl_obs[s + 'sigma']**2 for s in r], -1) for r in slots], -2)

    # Missing values count as zero. To first order a corrected value also needs the other
    # value in its row and in its column, leaking in at the D-term level; that only matters
    # when the neighbour is large: the parallel hands on a same-feed baseline, every value
    # on a circular-linear one. Values missing such a neighbour are set to NaN.
    have = np.isfinite(vis) & np.isfinite(var)
    vis, var = np.where(have, vis, 0), np.where(have, var, 0)
    big = np.eye(2, dtype=bool) if feeds[0] == feeds[1] else np.ones((2, 2), dtype=bool)
    need = have | ~big
    keep = have & need[:, ::-1, :] & need[:, :, ::-1]

    vis = np.where(keep, j1inv @ vis @ j2inv_h, np.nan)
    # each corrected slot sums all four, weighted by |J1^-1|^2 and |J2^-1|^2
    var = np.where(keep, np.abs(j1inv)**2 @ var @ np.abs(j2inv_h)**2, np.nan)

    bl_obs = bl_obs.copy()
    for i in range(2):
        for j in range(2):
            bl_obs[slots[i][j] + 'vis'] = vis[:, i, j]
            bl_obs[slots[i][j] + 'sigma'] = np.sqrt(var[:, i, j])
    return bl_obs


def plot_tarr_dterms(tarr, keys=None, label=None, legend=True, clist=ehc.SCOLORS,
                     rangex=False, rangey=False, markersize=2 * ehc.MARKERSIZE,
                     show=True, grid=True, export_pdf="", auto_order=True):

    if auto_order:
        # Ensure that the plot will put the stations in alphabetical order
        keys = np.argsort(tarr['site'])  # range(len(tarr))
    else:
        keys = range(len(tarr))

    colors = iter(clist)

    if export_pdf != "":
        fig, axes = plt.subplots(nrows=1, ncols=2, sharey=True, sharex=True, figsize=(16, 8))
    else:
        fig, axes = plt.subplots(nrows=1, ncols=2, sharey=True, sharex=True)

    for key in keys:

        # get the label
        site = str(tarr[key]['site'])
        if label is None:
            bllabel = str(site)
        else:
            bllabel = label + ' ' + str(site)
        color = next(colors)

        axes[0].plot(np.real(tarr[key]['dr']), np.imag(tarr[key]['dr']),
                     color=color, marker='o', markersize=markersize,
                     label=bllabel, linestyle='none')
        axes[0].set_title("Right D-terms")
        axes[0].set_xlabel("Real")
        axes[0].set_ylabel("Imaginary")

        axes[1].plot(np.real(tarr[key]['dl']), np.imag(tarr[key]['dl']),
                     color=color, marker='o', markersize=markersize,
                     label=bllabel, linestyle='none')
        axes[1].set_title("Left D-terms")
        axes[1].set_xlabel("Real")
        axes[1].set_ylabel("Imaginary")

    axes[0].axhline(y=0, color='k')
    axes[0].axvline(x=0, color='k')
    axes[1].axhline(y=0, color='k')
    axes[1].axvline(x=0, color='k')

    if grid:
        axes[0].grid()
        axes[1].grid()

    if rangex:
        axes[0].set_xlim(rangex)
        axes[1].set_xlim(rangex)

    if rangey:
        axes[0].set_ylim(rangey)
        axes[1].set_ylim(rangey)

    if legend:
        axes[1].legend(loc='center left', bbox_to_anchor=(1, 0.5))

    if export_pdf != "":
        fig.savefig(export_pdf, bbox_inches='tight')

    return axes


def plot_compare_gains(caltab1, caltab2, obs, sites='all', pol='p1', gain_type='amp', ang_unit='deg',
                       scan_avg=True, site_name_dict=None, fontsize=13, legend_fontsize=13,
                       yscale='log', legend=True, clist=ehc.SCOLORS,
                       rangex=False, rangey=False, scalefac=[0.9, 1.1],
                       markersize=[2 * ehc.MARKERSIZE], show=True, grid=False,
                       axislabels=True, remove_ticks=False, axis=False,
                       export_pdf=""):

    colors = iter(clist)

    if ang_unit == 'deg':
        angle = ehc.DEGREE
    else:
        angle = 1.0

    # axis
    if axis:
        x = axis
    else:
        fig = plt.figure()
        x = fig.add_subplot(1, 1, 1)

    if scan_avg:
        caltab1 = caltab1.scan_avg(obs, incoherent=True)
        caltab2 = caltab2.scan_avg(obs, incoherent=True)

    # sites
    if (isinstance(sites,str) and sites.lower() == 'all'):
        sites = list(set(caltab1.gains.keys()).intersection(caltab2.gains.keys()))

    if isinstance(sites,str):
        sites = [sites]

    if len(sites)==0:
        sites = list(set(caltab1.gains.keys()).intersection(caltab2.gains.keys()))

    if site_name_dict is None:
        site_name_dict = {}
        for site in sites:
            site_name_dict[site] = site

    if len(markersize) == 1:
        markersize = markersize * np.ones(len(sites))

    maxgain = 0.0
    mingain = 10000

    for s in range(len(sites)):

        site = sites[s]
        gains1 = caltab1.gains[site][pol.lower() + 'scale']
        gains2 = caltab2.gains[site][pol.lower() + 'scale']

        if gain_type == 'amp':
            gains1 = np.abs(gains1)
            gains2 = np.abs(gains2)
            ylabel = 'Amplitudes'  # r'$|G|$'

        if gain_type == 'phase':
            gains1 = np.angle(gains1) / angle
            gains2 = np.angle(gains2) / angle
            if ang_unit == 'deg':
                ylabel = r'arg($|G|$) ($^\circ$)'
            else:
                ylabel = 'Phases (radian)'  # r'arg($|G|$) (radian)'

        # print a line
        maxgain = np.nanmax([maxgain, np.nanmax(gains1), np.nanmax(gains2)])
        mingain = np.nanmin([mingain, np.nanmin(gains1), np.nanmin(gains2)])

        # mark the gains on the plot
        plt.plot(gains1, gains2, marker='.', linestyle='None', color=next(
            colors), markersize=markersize[s], label=site_name_dict[site])

    plt.xticks(fontsize=fontsize)
    plt.yticks(fontsize=fontsize)

    plt.axes().set_aspect('equal')

    if rangex:
        x.set_xlim(rangex)
    else:
        x.set_xlim([mingain * scalefac[0], maxgain * scalefac[1]])
    if rangey:
        x.set_ylim(rangey)
    else:
        x.set_ylim([mingain * scalefac[0], maxgain * scalefac[1]])

    plt.plot([mingain * scalefac[0], maxgain * scalefac[1]],
             [mingain * scalefac[0], maxgain * scalefac[1]], 'grey', linewidth=1)

    # labels
    if axislabels:
        x.set_xlabel('Ground Truth Gain ' + ylabel, fontsize=fontsize)
        x.set_ylabel('Recovered Gain ' + ylabel, fontsize=fontsize)
    else:
        x.tick_params(axis="y", direction="in", pad=-30)
        x.tick_params(axis="x", direction="in", pad=-18)

    if remove_ticks:
        plt.setp(x.get_xticklabels(), visible=False)
        plt.setp(x.get_yticklabels(), visible=False)

    if legend:
        plt.legend(frameon=False, fontsize=legend_fontsize)

    if yscale == 'log':
        x.set_yscale('log')
        x.set_xscale('log')
    if grid:
        x.grid()
    if export_pdf != "" and not axis:
        fig.savefig(export_pdf, bbox_inches='tight')
    if show:
        #plt.show(block=False)
        ehc.show_noblock()

    return x
