/*---------------------------------------------------------------------------*\
Copyright (C) 2022 Matthias Renaud, Cyrille Bonamy, Julien Chauchat
                   and contributors

License
    This file is part of sedExnerFoam.

    sedExnerFoam is free software: you can redistribute it and/or modify it
    under the terms of the GNU General Public License as published by
    the Free Software Foundation, either version 3 of the License, or
    (at your option) any later version.

    sedExnerFoam is distributed in the hope that it will be useful, but WITHOUT
    ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or
    FITNESS FOR A PARTICULAR PURPOSE.  See the GNU General Public License
    for more details.

    You should have received a copy of the GNU General Public License
    along with sedExnerFoam.  If not, see <http://www.gnu.org/licenses/>.

Description
    Modified Richardson and Zaki law that vanishes at CsMax:
        f = (1 - Cs)^(n - 1) ((1 - Cs/CsMax) neg(Cs - CsMax))^CsMax
    Keyword: n (required).

\*---------------------------------------------------------------------------*/
#ifndef ZakiModified_H
#define ZakiModified_H

#include "hindranceModel.H"

namespace Foam
{
namespace settlingModels
{

class ZakiModified
:
    public hindranceModel
{

public:

    //- Runtime type information
    TypeName("ZakiModified");


    // Constructors

    //- Construct from components
    ZakiModified(const dictionary& dict);


    //- Destructor
    virtual ~ZakiModified();


    // Member functions
    tmp<volScalarField> hindrance
    (
        const volScalarField& C,
        const dimensionedScalar& Cmax
    ) const;
};

} // End namespace settlingModels
} // End namespace Foam

#endif
