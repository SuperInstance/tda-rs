# Changelog

## 0.2.0

- Filtrations include the simplices needed to close holes in the highest dimension asked for.
- Faces are always reduced before their simplices.
- Bottleneck and Wasserstein distances match to the diagonal properly, per dimension,
  and are infinite when essential classes do not correspond. Wasserstein is solved exactly.
- Landscapes include the points where layers cross; norms and distances are exact.
- Mapper covers the whole filter range; the default is now one cluster per interval.
- The Cech complex uses the smallest enclosing ball (it was a Rips complex).
- The alpha complex gives each edge its right radius and does not double-fill cocircular
  points; other than 2D is now an error.
- Confidence band is a bootstrap quantile.
- `verify_nerve_theorem` is now `nerve_of_cover`: it verified nothing.
- Builders and analyses return `Result`; sizes are capped.
- Licence is MIT.
