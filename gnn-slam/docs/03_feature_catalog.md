# Feature catalog

## Node features

Node features include vehicle-relative coordinates, range, sine/cosine bearing,
node kind, cone colour, local density, degree, neighbourhood displacement
statistics, covariance eigenvalues, and anisotropy. Properties unavailable for
a node are explicitly masked.

## Edge features

Directed edges may contain relative displacement, Euclidean distance,
orientation, local density variation, and relative bearing.

## Primary-path attributes

Primary routes retain total length, direct distance, tortuosity, intermediate
count, segment statistics, angular variation, perpendicular deviation, deviation
skewness, and mean sampling density.

## Feature policy

Features are normalized only when fitted from training data. Constant and
near-constant columns are removed; missing node-type properties use dedicated
masks rather than arbitrary numerical substitutes.