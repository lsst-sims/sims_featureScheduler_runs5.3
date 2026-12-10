import numpy as np
import healpy as hp
from rubin_scheduler.scheduler.utils import Footprint, IntRounded
from rubin_scheduler.scheduler.basis_functions import FootprintBasisFunction, BaseBasisFunction
from rubin_scheduler.utils import DEFAULT_NSIDE, SURVEY_START_MJD
import rubin_scheduler.scheduler.features as features


class FootprintCount(Footprint):
    """Rather than normalized footprint, return the raw
    step function value at each HEALpix. Units will now
    be counts/year rather than defining relative counts 
    desired between bands. """

    def _update_mjd(self, mjd, norm=False):
        if mjd != self.mjd_current:
            self.mjd_current = mjd
            t_elapsed = mjd - self.mjd_start

            norm_coverage = self.step_func(t_elapsed, self.phase)
            norm_coverage -= self.zero
            self.current_footprints = self.footprints * norm_coverage


class DriveNObsPerSeason(BaseBasisFunction):
    """
    """
    def __init__(
        self,
        bandname="r",
        nside=DEFAULT_NSIDE,
        footprint=None,
        n_obs=1,
        season_start_hour=-4.0,
        season_end_hour=2.0,
        mjd_start=SURVEY_START_MJD,
    ):

        super(DriveNObsPerSeason, self).__init__(nside=nside, bandname=bandname)
        self.footprint = footprint
        self.n_obs = n_obs
        self.season_start_hour = (season_start_hour) * np.pi / 12.0  # To radians
        self.season_end_hour = season_end_hour * np.pi / 12.0  # To radians

        self.survey_features["n_in_season"] = features.NObservationsCurrentSeason(
            nside=nside, bandname=bandname, mjd_start=mjd_start
        )
        self.result = np.zeros(hp.nside2npix(nside), dtype=float)
        if footprint is not None:
            self.out_footprint = np.where((footprint == 0) | np.isnan(footprint))
        else:
            self.out_footprint = []

    def __call__(self, conditions, indx=None):
        result = self.result.copy()
        result += self.n_obs
        result -= self.survey_features["n_in_season"].feature
        # let's ramp up the weight depending on how far into the
        # observing season the healpix is
        mid_season_ra = (conditions.sun_ra + np.pi) % (2.0 * np.pi)
        # relative RA
        relative_ra = (conditions.ra - mid_season_ra) % (2.0 * np.pi)
        relative_ra = (self.season_end_hour - relative_ra) % (2.0 * np.pi)
        # ok, now
        relative_ra[
            np.where(IntRounded(relative_ra) > IntRounded(self.season_end_hour - self.season_start_hour))
        ] = 0

        weight = relative_ra / (self.season_end_hour - self.season_start_hour)
        result *= weight

        # Never needs to go negative
        result[np.where(result < 0)] = 0

        # mask off anything outside the footprint
        result[self.out_footprint] = 0
        return result


class FootprintCountBasisFunction(FootprintBasisFunction):
    """Use a FootprintCount for when you want to specify
    explicit number of observations rather than ratios.

    Parameters
    ----------
    footprint : `FootprintCount`
        The footprint is now expected to be a FootprintCount
        object.
    mult_factor : `float`
        Factor to mulitiply footprint by. For a footprint
        with values on 1, mult_factor will set the number of visits 
        per year desired. 
    mask_below_val : `float`
        Mask where the basis function drops below this value. 
        Can be used to prevent footprint from getting too far
        ahead.
    mask_above_count : `float`
        Mask where the total number of visits exceeds.
    """
    def __init__(
        self,
        bandname="r",
        nside=DEFAULT_NSIDE,
        footprint=None,
        out_of_bounds_val=-10.0,
        filtername=None,
        seeing_fwhm_max=None,
        seeing_fill_value=100.0,
        mult_factor=3,
        mask_reward_below=-2,
        mask_above_count=7,
        mask_val=np.nan

    ):

        super().__init__(
            bandname=bandname,
            nside=nside,
            footprint=footprint,
            out_of_bounds_val=out_of_bounds_val,
            filtername=filtername,
            seeing_fwhm_max=seeing_fwhm_max,
            seeing_fill_value=seeing_fill_value,
        )
        self.mult_factor = mult_factor
        self.mask_reward_below = mask_reward_below
        self.mask_above_count = mask_above_count
        self.mask_val = mask_val

    def __call__(self, conditions, indx=None):

        desired_footprint_counts = self.footprint(conditions.mjd)[self.bandname]

        result = desired_footprint_counts*self.mult_factor - self.survey_features["N_obs"].feature

        if self.mask_reward_below is not None:
            indx = np.where(result <= self.mask_reward_below)[0]
            result[indx] = self.mask_val
        if self.mask_above_count is not None:
            indx = np.where(self.survey_features["N_obs"].feature >= self.mask_above_count)[0]
            result[indx] = self.mask_val

        return result


class FootprintCountNBasisFunction(FootprintBasisFunction):
    """Drive N obs per season

    Parameters
    ----------
    footprint : `FootprintCount`
        The footprint is now expected to be a FootprintCount
        object. Maybe a regular footprint would work too.
    mult_factor : `float`
        Factor to mulitiply footprint by. For a footprint
        with values on 1, mult_factor will set the number of visits 
        per year desired. 
    mask_below_val : `float`
        Mask where the basis function drops below this value. 
        Can be used to prevent footprint from getting too far
        ahead.
    mask_above_count : `float`
        Mask where the total number of visits exceeds.
    """
    def __init__(
        self,
        bandname="r",
        nside=DEFAULT_NSIDE,
        footprint=None,
        out_of_bounds_val=-10.0,
        filtername=None,
        seeing_fwhm_max=None,
        seeing_fill_value=100.0,
        n_per_season=1,
        mask_reward_below=0,
        mask_val=0,
    ):

        super().__init__(
            bandname=bandname,
            nside=nside,
            footprint=footprint,
            out_of_bounds_val=out_of_bounds_val,
            filtername=filtername,
            seeing_fwhm_max=seeing_fwhm_max,
            seeing_fill_value=seeing_fill_value,
        )
        self.n_per_season = n_per_season
        self.mask_reward_below = mask_reward_below
        self.mask_val = mask_val

        # Pull the MJD start from the footprint object
        mjd_start = footprint.mjd_start

        self.survey_features["N_obs_in_season"] = features.NObservationsCurrentSeason(nside=nside,
                                                                                      bandname=bandname,
                                                                                      mjd_start=mjd_start
                                                                                      )

    def __call__(self, conditions, indx=None):

        desired_footprint_counts = self.footprint(conditions.mjd)[self.bandname]

        over_unity = np.where(desired_footprint_counts >= 1)[0]
        # Normalize so it maxes out at 1. Thus removing any desired from last season
        desired_in_season_norm = desired_footprint_counts + 0
        desired_in_season_norm[over_unity] -= np.floor(desired_in_season_norm[over_unity])

        result = desired_in_season_norm*self.n_per_season - self.survey_features["N_obs_in_season"].feature

        if self.mask_reward_below is not None:
            indx = np.where(result <= self.mask_reward_below)[0]
            result[indx] = self.mask_val

        return result

